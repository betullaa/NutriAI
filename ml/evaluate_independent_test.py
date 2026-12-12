"""Preregister and run the held-out ID/Non-Food protocol, without downloading data."""

import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

import collect_hybrid_calibration as collector
import evaluate_hybrid_policy as hybrid
from calibrate_mobilenet_confidence import BIN_COUNT, IDLogits, evaluate as confidence_metrics
from prepare_food5k_non_food import (
    _parse_food5k_member_path, _validate_zip_member_safety, inspect_and_validate_food5k_zip,
)
from prepare_non_food_dataset import (
    DHASH_SUSPICIOUS_THRESHOLD, PHASH_SUSPICIOUS_THRESHOLD, compute_dhash_64, compute_phash_64,
    legacy_compat_image_hash,
)
from app.services import hybrid_food_analyzer as production, raw90_rules
from app.utils.image_processing import MAX_FILE_SIZE_BYTES, validate_and_process_image

VERSION = "nutriai-independent-v1"
COUNTS = {"ID": 1147, "NON_FOOD": 500}
ARCHIVE_SHA256 = "6838829edbb56c4859e733960050d2a59974e52848093a61abdcfb1b9a580f09"
CHECKPOINT_SHA256 = "6724be8e858d726b0a1d2e2004eaccca906e16a1a14ebf12c81a24cb8a786d3a"
OLLAMA_DIGEST = "5ced39dfa4bac325dc183dd1e4febaa1c46b3ea28bce48896c8e69c1e79611cc"
ENGINES = ("mobilenet", "ollama")
SYSTEMS = (*hybrid.REFERENCES, "raw_90")
EVAL_ARROW = collector.EVAL_ARROW
TEST_ARROW = EVAL_ARROW.replace("-eval.arrow", "-test.arrow")
TRAIN_ARROW = EVAL_ARROW.replace("-eval.arrow", "-train.arrow")


@dataclass(frozen=True)
class HeldOut:
    record_id: str
    kind: str
    truth: str
    locator: int | str
    raw_sha256: str
    processed_sha256: str


def seal(path: Path, payload: dict) -> str:
    digest = collector.bytes_sha256(collector.canonical_json(payload))
    content = collector.canonical_json({"sha256": digest, "payload": payload})
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"{path.name}: sabitlenmiş dosya farklı.")
    else:
        collector.atomic_write(path, content)
    return digest


def unseal(path: Path) -> tuple[dict, str]:
    envelope = json.loads(path.read_bytes())
    payload, digest = envelope["payload"], envelope["sha256"]
    if digest != collector.bytes_sha256(collector.canonical_json(payload)):
        raise ValueError(f"{path.name}: bütünlük özeti uyuşmuyor.")
    return payload, digest


def frozen_inputs() -> dict:
    root = collector.OUTPUTS_DIR
    conf = json.loads((root / "mobilenet_temperature_scaling/results.json").read_bytes())
    policy = json.loads((root / "hybrid_policy_offline/frozen_policy.json").read_bytes())
    original = json.loads((root / "hybrid_policy_offline/preregistered_policies.json").read_bytes())
    labels = json.loads((root / "ollama_label_matching/frozen_rules.json").read_bytes())
    for data, field, expected in (
        (policy, "configuration", raw90_rules.POLICY_SHA256),
        (original, "configuration", policy["configuration"]["preregistered_sha256"]),
        (labels, "rules", raw90_rules.LABEL_RULE_SHA256),
    ):
        if collector.bytes_sha256(collector.canonical_json(data[field])) != expected or data["sha256"] != expected:
            raise ValueError("Önceki dondurulmuş manifest doğrulanamadı.")
    rules = labels["rules"]
    if (rules["version"] != raw90_rules.LABEL_RULE_VERSION
            or production.ALIAS_TO_25_CLASS != rules["production_aliases"]
            or raw90_rules.EXTRA_ALIASES != rules["added_aliases"]
            or sorted(raw90_rules.AMBIGUOUS_TERMS) != rules["ambiguous"]
            or sorted(raw90_rules.GENERIC_TERMS) != rules["generic"]
            or sorted(raw90_rules.OUTSIDE_TERMS) != rules["outside"]):
        raise ValueError("Üretim etiket tabloları dondurulmuş kurallarla uyuşmuyor.")
    choice = policy["configuration"]["selected"]
    temperature = policy["configuration"]["temperature"]
    if (choice != {"name": "raw_90", "energy": raw90_rules.ENERGY_THRESHOLD,
                   "confidence_kind": "raw", "confidence_min": raw90_rules.MIN_RAW_MSP}
            or conf["temperature"] != temperature or conf["fit_split"] != "dev_cal"
            or original["configuration"]["id_evaluation_only"] != hybrid.ID_EVAL
            or original["configuration"]["ood_evaluation_only"] != hybrid.OOD_EVAL):
        raise ValueError("Sabit sıcaklık, üretim politikası veya değerlendirme sözlüğü uyuşmuyor.")
    implementation = (Path(__file__), Path(collector.__file__), Path(hybrid.__file__),
                      Path(production.__file__), Path(raw90_rules.__file__),
                      Path(confidence_metrics.__code__.co_filename),
                      *(collector.BACKEND / f"app/{name}" for name in (
                          "config.py", "services/food_classifier.py", "services/food_recognition.py",
                          "utils/image_processing.py",
                      )))
    return {
        "version": VERSION, "counts": COUNTS, "systems": SYSTEMS, "temperature": temperature,
        "label_sha256": labels["sha256"], "policy_sha256": policy["sha256"], "production_policy": choice,
        "checkpoint_sha256": CHECKPOINT_SHA256, "ollama_digest": OLLAMA_DIGEST,
        "archive_sha256": ARCHIVE_SHA256, "ece_equal_width_bins": BIN_COUNT,
        "id_dictionary": hybrid.ID_EVAL, "ood_dictionary": hybrid.OOD_EVAL,
        "code_sha256": {p.name: collector.file_sha256(p) for p in implementation},
        "protocol": {
            "cohorts": "TurkishFoods-25 test; Food-5K evaluation class 0; no independent OOD food",
            "multiclass": "MobileNet only; full ID denominator; macro F1 over the 25 fixed classes",
            "calibration": "MobileNet ID only; NLL natural log; Brier summed over classes; fixed temperature",
            "systems": "same complete paired cohort; abstentions count against ID recall; no nutrition calls",
            "accepted_accuracy": "correct labels / predicted across both groups; unmapped labels count as unverified",
            "coverage_wrong_uncertain": "all rows in the reported group or pooled cohort",
            "non_food": "not_food and predicted respectively / all Non-Food",
            "latency": "success-only model durations by engine and group; mean, median, p95; not HTTP latency",
            "isolation": "exact collision blocks collection; pHash/dHash candidates require explicit audit receipt",
        },
    }


class Sources:
    """Open only approved local sources, and no Food-5K food-class member."""

    def __init__(self, archive: Path):
        from datasets import Dataset

        self.archive = archive.resolve()
        arrow = collector.checked_path(collector.DATA_DIR, TEST_ARROW)
        self.hashes = {"test_arrow": collector.file_sha256(arrow), "food5k_zip": collector.file_sha256(self.archive)}
        if self.hashes["food5k_zip"] != ARCHIVE_SHA256:
            raise ValueError("Food-5K ZIP, hazırlık manifestinde kaydedilen arşivle uyuşmuyor.")
        self.id = Dataset.from_file(str(arrow))
        self.classes = self.id.features["label"].names
        if len(self.id) != COUNTS["ID"] or set(self.classes) != set(collector.EXPECTED_25_CLASSES):
            raise ValueError("TurkishFoods-25 bağımsız test şeması veya sayısı geçersiz.")

    def __enter__(self):
        self.zip = ZipFile(self.archive)
        try:
            _, summary = inspect_and_validate_food5k_zip(self.zip)
            if summary["header_counts_by_split_and_class"]["evaluation"] != {"0": COUNTS["NON_FOOD"], "1": 500}:
                raise ValueError("Food-5K evaluation üye sayısı uyuşmuyor.")
            self.members = {entry.filename: entry for entry in self.zip.infolist() if is_non_food_member(entry)}
            return self
        except BaseException:
            self.zip.close()
            raise

    def __exit__(self, *exc):
        self.zip.close()

    def descriptors(self):
        for index, label in enumerate(self.id.data.column("label").to_pylist()):
            if type(label) is not int or not 0 <= label < len(self.classes):
                raise ValueError("Bağımsız ID etiketi geçersiz.")
            yield f"tf25_test:{index:04d}", "ID", self.classes[label], index
        for member in sorted(self.members):
            yield f"food5k_evaluation:{member}", "NON_FOOD", "non_food", member

    def read(self, kind: str, locator: int | str) -> bytes:
        if kind == "ID" and type(locator) is int and 0 <= locator < len(self.id):
            return arrow_bytes(self.id, locator)
        if kind == "NON_FOOD" and isinstance(locator, str) and locator in self.members:
            return bounded_member(self.zip, self.members[locator])
        raise ValueError("Bağımsız kaynak konumu geçersiz.")


def is_non_food_member(info) -> bool:
    if info.is_dir():
        return False
    parsed = _parse_food5k_member_path(_validate_zip_member_safety(info))
    return bool(parsed and parsed["split_name"] == "evaluation" and parsed["class_id"] == "0")


def bounded_member(archive, info) -> bytes:
    if not is_non_food_member(info):
        raise ValueError("Yalnızca Food-5K evaluation/non_food üyeleri okunabilir.")
    with archive.open(info) as stream:
        raw = stream.read(MAX_FILE_SIZE_BYTES + 1)
    if len(raw) != info.file_size or len(raw) > MAX_FILE_SIZE_BYTES:
        raise ValueError("Food-5K üyesinin uzunluğu geçersiz.")
    return raw


def arrow_bytes(dataset, index: int) -> bytes:
    entry = dataset.data.slice(index, 1).column("image")[0].as_py()
    raw = entry.get("bytes") if entry else None
    if not raw or len(raw) > MAX_FILE_SIZE_BYTES:
        raise ValueError("Arrow görsel baytları yok veya boyutu geçersiz.")
    return raw


def preprocess(raw: bytes) -> bytes:
    with Image.open(io.BytesIO(raw)) as image:
        fmt = image.format
    result = validate_and_process_image(raw, fmt)
    if result.error or not result.processed_data:
        raise ValueError("Bağımsız görsel backend ön işleminden geçemedi.")
    return result.processed_data


def signatures(raw: bytes) -> tuple[str, str, int, int]:
    with Image.open(io.BytesIO(raw)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return (collector.bytes_sha256(raw), legacy_compat_image_hash(image),
                int(compute_phash_64(rgb), 16), int(compute_dhash_64(rgb), 16))


def references() -> dict:
    from datasets import Dataset

    data = collector.DATA_DIR
    train = Dataset.from_file(str(collector.checked_path(data, TRAIN_ARROW)))
    sources = {}
    with collector.checked_path(data, "clean_train_25.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 8507 or len({row["original_index"] for row in rows}) != 8507:
        raise ValueError("Kullanılan MobileNet eğitim indeksi doğrulanamadı.")
    for row in rows:
        index = int(row["original_index"])
        sig = signatures(arrow_bytes(train, index))
        if sig[1] != row["sha256"]:
            raise ValueError("Eğitim görselinin RGB özeti indeksle uyuşmuyor.")
        sources[f"train:{index}"] = sig

    development = collector.DevelopmentImages(data)
    for samples in collector.load_indices().values():
        for sample in samples:
            sig = signatures(development.read(sample))
            if sample.rgb_sha256 not in sig[:2]:
                raise ValueError("Geliştirme görselinin özeti indeksle uyuşmuyor.")
            sources[f"{sample.split}:{sample.record_id}"] = sig

    # Previously inspected staging samples and stress examples can also compromise independence.
    for filename in ("food5k_non_food_staging.csv", "non_food_staging.csv", "wikimedia_non_food_dev_49.csv"):
        path = collector.checked_path(data, f"hybrid_calibration/{filename}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                digests = [row.get(field, "") for field in ("original_sha256", "rgb_sha256", "compat_rgb_sha256")]
                valid_hashes = list(dict.fromkeys(x for x in digests if collector.is_valid_sha256_hex(x)))
                if not valid_hashes or not row["phash_64"] or not row["dhash_64"]:
                    raise ValueError(f"{filename}: eksik izolasyon özeti.")
                for digest in valid_hashes:
                    sources[f"{filename}:{row['record_id']}:{digest[:12]}"] = (
                        digest, digest, int(row["phash_64"], 16), int(row["dhash_64"], 16),
                    )
    return sources


def overlap_report(reference: dict, holdout: dict) -> dict:
    keys = list(reference) + list(holdout)
    values = list(reference.values()) + list(holdout.values())
    exact_index = {}
    for ref, sig in zip(keys, values, strict=True):
        for digest in set(sig[:2]):
            exact_index.setdefault(digest, []).append(ref)
    perceptual = np.array([sig[2:] for sig in values], dtype=np.uint64)
    exact = []
    near = []
    # Compare each test item with references and earlier test items exactly once.
    for offset, (record_id, sig) in enumerate(holdout.items(), start=len(reference)):
        exact_matches = {other for digest in sig[:2] for other in exact_index[digest]}
        neighbors = set(keys[:offset])
        for other in sorted(exact_matches & neighbors):
            exact.append([record_id, other])
        distance = np.bitwise_count(perceptual[:offset] ^ np.array(sig[2:], dtype=np.uint64))
        hits = np.flatnonzero((distance[:, 0] <= PHASH_SUSPICIOUS_THRESHOLD)
                              | (distance[:, 1] <= DHASH_SUSPICIOUS_THRESHOLD))
        for hit in hits:
            if keys[hit] not in exact_matches:
                near.append([record_id, keys[hit], int(distance[hit, 0]), int(distance[hit, 1])])
    return {"exact_collisions": exact, "near_candidates": near,
            "reference_count": len(reference), "phash_max": PHASH_SUSPICIOUS_THRESHOLD,
            "dhash_max": DHASH_SUSPICIOUS_THRESHOLD}


def prepare(root: Path, protocol_sha: str, source: Sources) -> str:
    rows, holdout = [], {}
    for record_id, kind, truth, locator in source.descriptors():
        if record_id in holdout:
            raise ValueError("Bağımsız kaynakta yinelenen kimlik.")
        raw = source.read(kind, locator)
        processed = preprocess(raw)
        sig = holdout[record_id] = signatures(raw)
        rows.append({
            "record_id": record_id, "kind": kind, "truth": truth, "locator": locator,
            "raw_sha256": sig[0], "processed_sha256": collector.bytes_sha256(processed),
        })
    if Counter(row["kind"] for row in rows) != COUNTS:
        raise ValueError("Bağımsız örnek sayıları uyuşmuyor.")
    reference = references()
    audit = overlap_report(reference, holdout)
    return seal(root / "cohort.json", {
        "protocol_sha256": protocol_sha, "source_hashes": source.hashes, "rows": rows,
        "reference_sha256": collector.bytes_sha256(collector.canonical_json(reference)),
        "audit": audit,
    })


def approved_rows(root: Path, protocol_sha: str, receipt: str | None) -> tuple[list[HeldOut], str, dict]:
    manifest, digest = unseal(root / "cohort.json")
    if manifest["protocol_sha256"] != protocol_sha:
        raise ValueError("Bağımsız manifest farklı bir protokole ait.")
    if manifest["audit"]["exact_collisions"]:
        raise ValueError("Tam veri çakışması bulundu. Bağımsız değerlendirme engellendi.")
    if manifest["audit"]["near_candidates"] and receipt != digest:
        raise ValueError("Yakın kopya adayları incelenmeli. Onaylanan manifestin SHA-256 özeti gerekli.")
    rows = [HeldOut(**row) for row in manifest["rows"]]
    if Counter(row.kind for row in rows) != COUNTS or len({row.record_id for row in rows}) != len(rows):
        raise ValueError("Manifest kapsamı veya kayıt kimlikleri geçersiz.")
    return sorted(rows, key=lambda row: row.record_id), digest, manifest["source_hashes"]


def record_identity(row: HeldOut, cohort_sha: str, engine: str, fingerprint: str) -> dict:
    return {
        "cohort_sha256": cohort_sha, "record_id": row.record_id, "engine": engine, "kind": row.kind,
        "config_fingerprint": fingerprint, "image_sha256": row.raw_sha256,
    }


def read_result(directory: Path, row: HeldOut, cohort_sha: str, engine: str, fingerprint: str) -> dict:
    stem = collector.bytes_sha256(row.record_id.encode())
    body, _ = unseal(collector.checked_path(directory, stem + ".json"))
    if (body["identity"] != record_identity(row, cohort_sha, engine, fingerprint)
            or body["processed_sha256"] != row.processed_sha256
            or not collector.valid_result(engine, body["result"])):
        raise ValueError(f"{row.record_id}/{engine}: tahmin kaydı geçersiz.")
    return body["result"]


async def collect_model(root, rows, cohort_sha, engine, config, read_image, process_image, predict):
    if engine not in ENGINES:
        raise ValueError("Geçersiz model.")
    fingerprint = collector.bytes_sha256(collector.canonical_json(config))
    engine_dir = collector.checked_path(root, f"predictions/{cohort_sha}/{engine}")
    seal(engine_dir / "configuration.json", config)
    counts = Counter(reused=0, completed=0, failed=0)
    for row in sorted(rows, key=lambda item: item.record_id):
        stem = collector.bytes_sha256(row.record_id.encode())
        try:
            read_result(engine_dir, row, cohort_sha, engine, fingerprint)
        except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
            pass
        else:
            counts["reused"] += 1
            continue
        try:
            raw = read_image(row.kind, row.locator)
            if collector.bytes_sha256(raw) != row.raw_sha256:
                raise ValueError("Ham görsel özeti uyuşmuyor.")
            processed = process_image(raw)
            if collector.bytes_sha256(processed) != row.processed_sha256:
                raise ValueError("İşlenmiş görsel özeti uyuşmuyor.")
            started = perf_counter()
            prediction = await predict(processed)
            result = {"duration_seconds": perf_counter() - started, **prediction}
            if not collector.valid_result(engine, result):
                raise ValueError("Model çıktısı eksik, geçersiz veya başarısız.")
        except Exception as exc:
            collector.atomic_write(collector.checked_path(engine_dir, stem + ".error.json"),
                                   collector.canonical_json({"record_id": row.record_id, "error_type": type(exc).__name__}))
            counts["failed"] += 1
            continue
        body = {"identity": record_identity(row, cohort_sha, engine, fingerprint),
                "processed_sha256": row.processed_sha256, "result": result}
        encoded = collector.canonical_json({"payload": body, "sha256": collector.bytes_sha256(collector.canonical_json(body))})
        collector.atomic_write(collector.checked_path(engine_dir, stem + ".json"), encoded)
        counts["completed"] += 1
    return dict(counts)


def production_decision(system: str, mobile, ollama: dict):
    # The frozen references call the production adapters, and raw_90 uses the
    # deployed decision implementation. No policy receives truth or data origin.
    if system != "raw_90":
        return hybrid.decide(hybrid.Policy(system), mobile, 0, ollama["status"], ollama["label"])
    result = production._ollama_result_to_decision({"status": ollama["status"], "food_name": ollama["label"]})
    if result.status == "predicted":
        result = production.reconcile_predictions(
            result.food_name, mobile, production.HybridCalibrationConfig(policy="raw_90"),
        )
    return hybrid.as_decision(result, result.branch or "ollama_" + result.status)


def summarize(cases: list, system: str) -> dict:
    groups = {"ID": Counter(), "NON_FOOD": Counter()}
    for row, mobile, ollama in cases:
        decision = production_decision(system, mobile, ollama)
        counts = groups[row.kind]
        counts["total"] += 1
        counts[decision.status] += 1
        if decision.status == "predicted":
            normalized = hybrid.matching.normalize(decision.label)
            label = hybrid.ID_EVAL.get(normalized) or hybrid.OOD_EVAL.get(normalized)
            counts["correct"] += row.kind == "ID" and row.truth == label
            counts["unverified"] += row.kind == "ID" and label is None

    def metrics(counts):
        total, accepted, correct = counts["total"], counts["predicted"], counts["correct"]
        return {
            "counts": {key: counts[key] for key in (
                "total", "predicted", "correct", "unverified", "not_food", "uncertain", "error",
            )},
            "accepted_accuracy": hybrid.ratio(correct, accepted),
            "coverage": hybrid.ratio(accepted, total),
            "known_wrong": hybrid.ratio(accepted - correct - counts["unverified"], total),
            "wrong_or_unverified": hybrid.ratio(accepted - correct, total),
            "uncertain": hybrid.ratio(counts["uncertain"], total),
        }

    id_group, non_food = groups["ID"], groups["NON_FOOD"]
    return {
        "pooled": metrics(id_group + non_food),
        "ID": metrics(id_group), "NON_FOOD": metrics(non_food),
        "id_correct": hybrid.ratio(id_group["correct"], id_group["total"]),
        "non_food_detected": hybrid.ratio(non_food["not_food"], non_food["total"]),
        "non_food_false_accept": hybrid.ratio(non_food["predicted"], non_food["total"]),
    }


def metrics_report(rows: list[HeldOut], predictions: dict, temperature: float) -> dict:
    cases, logits, labels = [], [], []
    times = {engine: {"ID": [], "NON_FOOD": []} for engine in ENGINES}
    classes = collector.EXPECTED_25_CLASSES
    for row in sorted(rows, key=lambda item: item.record_id):
        mobile = predictions["mobilenet"][row.record_id]
        ollama = predictions["ollama"][row.record_id]
        cases.append((row, hybrid.production_mobile(mobile), ollama))
        for engine, result in (("mobilenet", mobile), ("ollama", ollama)):
            times[engine][row.kind].append(result["duration_seconds"])
        if row.kind == "ID":
            logits.append([mobile["logits"][label] for label in classes])
            labels.append(classes.index(row.truth))
    data = IDLogits("independent_test", np.array(logits), np.array(labels))
    raw, raw_ranks = confidence_metrics(data, 1.0)
    calibrated, ranks = confidence_metrics(data, temperature)
    if not np.array_equal(raw_ranks, ranks):
        raise ValueError("Sıcaklık ölçeklemesi sınıf sıralamasını değiştirdi.")
    return {
        "systems": {system: summarize(cases, system) for system in SYSTEMS},
        "mobilenet_multiclass": {"ID_count": len(labels), "before": raw, "after": calibrated,
                                 "top1_correct_count": int((ranks[:, 0] == labels).sum()),
                                 "top3_correct_count": int((ranks[:, :3] == np.array(labels)[:, None]).any(axis=1).sum())},
        "model_seconds": {
            engine: {group: {"count": len(values), "mean": float(np.mean(values)),
                             "median": float(np.median(values)), "p95": float(np.quantile(values, 0.95))}
                     for group, values in groups.items() if values}
            for engine, groups in times.items()
        },
    }


def load_predictions(root, rows, cohort_sha):
    predictions = {}
    fingerprints = {}
    expected_files = {collector.bytes_sha256(row.record_id.encode()) + ".json" for row in rows}
    for engine in ENGINES:
        directory = collector.checked_path(root, f"predictions/{cohort_sha}/{engine}")
        config, fingerprint = unseal(directory / "configuration.json")
        verify_model(engine, config)
        found = {p.name for p in directory.glob("*.json")
                 if p.name != "configuration.json" and not p.name.endswith(".error.json")}
        if found != expected_files:
            raise ValueError(f"{engine}: eşlenmiş tam bağımsız tahmin kümesi gerekli.")
        predictions[engine] = {row.record_id: read_result(directory, row, cohort_sha, engine, fingerprint) for row in rows}
        fingerprints[engine] = fingerprint
    return predictions, fingerprints


def verify_model(engine: str, config: dict) -> None:
    identity = {"mobilenet": ("checkpoint_sha256", CHECKPOINT_SHA256),
                "ollama": ("model_digest", OLLAMA_DIGEST)}
    key, expected = identity[engine]
    if config.get(key) != expected:
        raise ValueError(f"{engine}: model, sabitlenen deney kimliğiyle uyuşmuyor.")


@contextmanager
def collection_lock(path: Path):
    """Prevent two live collectors from processing the same cohort concurrently."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        if sys.platform == "win32":
            from msvcrt import LK_NBLCK, LK_UNLCK, locking

            locking(stream.fileno(), LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                locking(stream.fileno(), LK_UNLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock

            flock(stream, LOCK_EX | LOCK_NB)
            try:
                yield
            finally:
                flock(stream, LOCK_UN)


async def collect_live(args, root, rows, cohort_sha, source):
    async def run(config, predict):
        verify_model(args.model, config)
        return await collect_model(root, rows, cohort_sha, args.model, config, source.read, preprocess, predict)

    if args.model == "mobilenet":
        return await run(*collector.create_mobilenet(args.device))
    import httpx
    from app.services.food_recognition import REQUEST_TIMEOUT

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, trust_env=False) as client:
        return await run(*await collector.create_ollama(client))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("protocol", "prepare", "collect", "evaluate"))
    parser.add_argument("--approved", action="store_true", help="Confirm separate authorization for held-out work.")
    parser.add_argument("--archive", type=Path, default=Path.home() / "Downloads/archive.zip")
    parser.add_argument("--reviewed-audit", help="SHA-256 of cohort after potential duplicates have been adjudicated.")
    parser.add_argument("--model", choices=ENGINES)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.command != "protocol" and not args.approved:
        parser.error("Bağımsız kaynaklar için sonraki aşamada açık onay ve --approved gerekir.")
    if args.command == "collect" and not args.model:
        parser.error("collect için --model gerekli.")
    try:
        protocol = frozen_inputs()
        output = collector.checked_path(collector.OUTPUTS_DIR.parent, f"outputs/{VERSION}")
        protocol_sha = seal(output / "protocol.json", protocol)
        if args.command == "protocol":
            print(f"Protokol SHA-256 {protocol_sha}")
            return 0
        if args.command == "prepare":
            with Sources(args.archive) as source:
                sha = prepare(output, protocol_sha, source)
            manifest, _ = unseal(output / "cohort.json")
            audit = manifest["audit"]
            print(f"Manifest {sha}. Tam çakışma {len(audit['exact_collisions'])}, yakın aday {len(audit['near_candidates'])}.")
            return int(bool(audit["exact_collisions"]))
        rows, cohort_sha, source_hashes = approved_rows(output, protocol_sha, args.reviewed_audit)
        if args.command == "collect":
            with collection_lock(collector.checked_path(output, "live_collection.lock")), Sources(args.archive) as source:
                if source.hashes != source_hashes:
                    raise ValueError("Bağımsız kaynak parmak izleri değişti.")
                stats = asyncio.run(collect_live(args, output, rows, cohort_sha, source))
            print(stats)
            return int(stats["failed"] > 0)
        predictions, fingerprints = load_predictions(output, rows, cohort_sha)
        report = metrics_report(rows, predictions, protocol["temperature"])
        result = {"protocol_sha256": protocol_sha, "cohort_sha256": cohort_sha,
                  "config_fingerprints": fingerprints, **report}
        sha = seal(output / "results.json", result)
        print(f"Bağımsız sonuçlar {sha}")
        return 0
    except KeyboardInterrupt:
        print("Kesildi. Başarılı tahminler korunur.", file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError, KeyError, AssertionError, OverflowError) as exc:
        print(f"Bağımsız değerlendirme durdu: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
