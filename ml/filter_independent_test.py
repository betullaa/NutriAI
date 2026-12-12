"""Derive and use the separately versioned conservative held-out cohort."""

import argparse
import asyncio
from collections import Counter, defaultdict
from pathlib import Path
import sys

import evaluate_independent_test as original
from collect_hybrid_calibration import OUTPUTS_DIR, bytes_sha256, canonical_json, checked_path, file_sha256

VERSION = "nutriai-independent-filtered-v1"
ORIGINAL_COHORT_SHA256 = "c0ff238b96ba17e50beba6608e944183ade142405972d7e1788a89c5a27a3cf9"


def derive(source: dict, protocol_sha: str, source_sha: str) -> dict:
    audit = source["audit"]
    rows = {row["record_id"]: row for row in source["rows"]}
    if len(rows) != len(source["rows"]):
        raise ValueError("Kaynak manifestte yinelenen test kimliği.")
    exact = {tuple(sorted((left, right))) for left, right in audit["exact_collisions"]}
    near = {}
    direct_refs = {ref for _, ref, _, _ in audit["near_candidates"]}
    for test_id, ref, phash, dhash in audit["near_candidates"]:
        parts = ref.split(":")
        if len(parts) == 3 and parts[0] == "food5k_non_food_staging.csv":
            split = "dev_cal" if parts[1].startswith("f5k_cal_") else "dev_val"
            canonical = f"{split}:{parts[1]}"
            if canonical in direct_refs:
                ref_id = canonical
            else:
                ref_id = ":".join(parts[:2])
        else:
            ref_id = ref
        key = tuple(sorted((test_id, ref_id)))
        item = near.setdefault(key, {"pHash": phash, "dHash": dhash, "source_refs": set()})
        if (item["pHash"], item["dHash"]) != (phash, dhash):
            raise ValueError("Aynı yakın aday çiftinde tutarsız mesafe.")
        item["source_refs"].add(ref)

    graph = defaultdict(set)
    for left, right in sorted(exact | near.keys()):
        if left == right or not ({left, right} & rows.keys()):
            raise ValueError("Denetim bağlantısında geçersiz test kimliği.")
        graph[left].add(right)
        graph[right].add(left)
    exclusions = {}
    pending = set(graph)
    while pending:
        component = set()
        todo = [min(pending)]
        while todo:
            node = todo.pop()
            if node not in component:
                component.add(node)
                todo.extend(graph[node] - component)
        pending.difference_update(component)
        tests = sorted(component & rows.keys())
        outside = component - rows.keys()
        exact_edges = sorted(edge for edge in exact if edge[0] in component)
        near_edges = sorted(edge for edge in near if edge[0] in component)
        mixed = len({rows[test]["kind"] for test in tests}) > 1
        reasons = []
        if outside:
            if any(set(edge) & outside for edge in exact_edges):
                reasons.append("exact_external")
            if any(set(edge) & outside for edge in near_edges):
                reasons.append("unresolved_near_external")
        if any(set(edge) <= rows.keys() for edge in near_edges):
            reasons.append("unresolved_near_within_test")
        if mixed:
            reasons.append("cross_cohort")
        if near_edges or outside or mixed:
            discard = tests
        else:
            # The same original source has fixed-width numeric record IDs.
            discard = tests[1:]
            reasons.append("exact_test_duplicate")
        details = {
            "reasons": reasons, "component": sorted(component),
            "exact_pairs": [list(edge) for edge in exact_edges],
            "near_candidates": [
                {"pair": list(edge), **near[edge], "source_refs": sorted(near[edge]["source_refs"])}
                for edge in near_edges
            ],
        }
        for record_id in discard:
            exclusions[record_id] = {"kind": rows[record_id]["kind"], **details}
    retained = rows.keys() - exclusions.keys()
    if any(left in retained and (right in retained or right not in rows)
           or right in retained and left not in rows for left, right in exact | near.keys()):
        raise ValueError("Filtrelenmiş kohortta denetim bağlantısı kaldı.")
    if any(left in retained or right in retained for left, right in near):
        raise ValueError("Çözümlenmemiş yakın aday kohortta kaldı.")

    def counts(ids):
        return dict(Counter(rows[record_id]["kind"] for record_id in ids))

    def classes(ids):
        return dict(sorted(Counter(rows[i]["truth"] for i in ids if rows[i]["kind"] == "ID").items()))

    return {
        "version": VERSION, "protocol_sha256": protocol_sha, "original_cohort_sha256": source_sha,
        "original_protocol_sha256": source["protocol_sha256"], "source_hashes": source["source_hashes"],
        "filtered_before_model_results": True,
        "near_pairs_input": len(audit["near_candidates"]), "near_pairs_unique": len(near),
        "counts_before": counts(sorted(rows)), "counts_after": counts(sorted(retained)),
        "excluded_counts": counts(sorted(exclusions)),
        "id_classes_before": classes(rows), "id_classes_after": classes(retained),
        "exclusions": dict(sorted(exclusions.items())),
        "rows": [rows[i] for i in sorted(retained)],
    }


def frozen_protocol(source_protocol, original_sha, counts):
    return {
        **source_protocol, "version": VERSION, "counts": counts,
        "original_protocol_sha256": original_sha, "original_cohort_sha256": ORIGINAL_COHORT_SHA256,
        "filtered_before_model_results": True, "filter_code_sha256": file_sha256(Path(__file__)),
        "filter_rule": (
            "Exclude every held-out node of any component containing an unresolved near edge, "
            "external reference or mixed cohorts. Only exact-only internal homogeneous components "
            "retain their lowest record ID. No model outputs or correctness used."
        ),
        "denominators": "Retained counts sealed in cohort.json. Original metric definitions remain in force.",
        "independent_ood_food": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("filter", "collect", "evaluate"))
    parser.add_argument("--approved", action="store_true")
    parser.add_argument("--model", choices=original.ENGINES)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--archive", type=Path, default=Path.home() / "Downloads/archive.zip")
    args = parser.parse_args(argv)
    if args.command != "filter" and not args.approved:
        parser.error("Gerçek bağımsız çalışma için ayrı onay ve --approved gerekir.")
    if args.command == "collect" and args.model is None:
        parser.error("collect için --model gerekli.")
    try:
        parent = OUTPUTS_DIR.parent
        base = checked_path(parent, f"outputs/{original.VERSION}")
        output = checked_path(parent, f"outputs/{VERSION}")
        cohort, digest = original.unseal(base / "cohort.json")
        old_protocol, old_sha = original.unseal(base / "protocol.json")
        if (digest != ORIGINAL_COHORT_SHA256 or cohort["protocol_sha256"] != old_sha
                or bytes_sha256(canonical_json(original.frozen_inputs())) != old_sha):
            raise ValueError("Orijinal denetim veya değerlendirme protokolü uyuşmuyor.")
        filtered = derive(cohort, "", digest)
        protocol = frozen_protocol(old_protocol, old_sha, filtered["counts_after"])
        protocol_sha = bytes_sha256(canonical_json(protocol))
        filtered["protocol_sha256"] = protocol_sha
        if args.command == "filter":
            original.seal(output / "protocol.json", protocol)
            cohort_sha = original.seal(output / "cohort.json", filtered)
            print("Protokol", protocol_sha, "Manifest", cohort_sha)
            print("Dışlanan", filtered["excluded_counts"], "Kalan", filtered["counts_after"])
            return 0
        loaded_protocol, frozen_sha = original.unseal(output / "protocol.json")
        loaded_cohort, cohort_sha = original.unseal(output / "cohort.json")
        if (frozen_sha != protocol_sha or loaded_protocol != protocol
                or loaded_cohort != filtered):
            raise ValueError("Filtrelenmiş manifest veya protokol kaynak denetimle uyuşmuyor.")
        rows = [original.HeldOut(**row) for row in loaded_cohort["rows"]]
        if args.command == "collect":
            with original.collection_lock(checked_path(output, "live_collection.lock")), original.Sources(args.archive) as source:
                if source.hashes != loaded_cohort["source_hashes"]:
                    raise ValueError("Bağımsız kaynak parmak izleri değişti.")
                stats = asyncio.run(original.collect_live(args, output, rows, cohort_sha, source))
            print(stats)
            return int(stats["failed"] > 0)
        predictions, fingerprints = original.load_predictions(output, rows, cohort_sha)
        report = original.metrics_report(rows, predictions, loaded_protocol["temperature"])
        print("Sonuç SHA-256", original.seal(output / "results.json", {
            "cohort_sha256": cohort_sha, "protocol_sha256": protocol_sha,
            "config_fingerprints": fingerprints, **report,
        }))
        return 0
    except KeyboardInterrupt:
        print("Kesildi. Geçerli tahminler korunur.", file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError, KeyError, AssertionError, OverflowError) as exc:
        print(f"Filtrelenmiş değerlendirme durdu: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
