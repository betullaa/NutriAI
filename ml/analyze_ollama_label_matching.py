"""Offline comparison of the production matcher and a frozen development proposal."""

from collections import Counter
from dataclasses import dataclass
import argparse
import json
from pathlib import Path
import sys
import unicodedata

from collect_hybrid_calibration import (
    OUTPUTS_DIR, SPLITS, atomic_write, bytes_sha256, canonical_json, checked_path,
    file_sha256, is_valid_sha256_hex, load_indices, valid_result,
)
from app.services import food_recognition as recognition
from app.services import hybrid_food_analyzer as baseline

RULE_VERSION = "4C.2-v1"
normalize = baseline.normalize_food_label

# Exact, whole-phrase equivalents. Broad names such as bagel, dumplings and
# stuffed peppers are deliberately excluded because they do not identify the dish.
NEW_ALIASES = {
    "cig_kofte": ("çiğ köftesi",),
    "hamsi": ("fried anchovies",),
    "lokum": ("Turkish delight", "Türk lokum"),
    "yaprak_sarma": ("stuffed grape leaves", "stuffed vine leaves", "yaprak dolması", "yaprak dolma"),
}
AMBIGUOUS = (
    "dolma", "dolması", "zeytinyağlı dolma", "etli dolma", "sarma", "sarması",
    "zeytinyağlı sarma", "etli sarma", "köfte", "meatballs", "yaprak",
    "fasulye", "beans", "pilav", "pilaf", "balık", "fried fish", "dumplings", "stuffed peppers",
)
GENERIC = (
    "food", "turkish food", "turkish dish", "meal", "dish", "mixed food",
    "türk yemeği", "türk yemekleri", "meksika yemeği", "çeşitli türk tatlıları",
    "çıtır çıtır yemek", "vegetable dish", "dessert", "fried potatoes",
)
OUTSIDE_NAMES = (
    "pide", "pizza", "pepperoni pizza", "pepperoni pizzası", "kabak dolması", "hamburger",
    "sushi", "tacos", "taco", "waffle", "waffles", "lazanya", "lasagne", "lasagna",
    "spaghetti bolognese", "caesar salad", "caesar salatası", "sezar salatası", "french fries",
    "patates kızartması", "hot dog", "sosisli ekmek", "pretzel", "bagel", "tortellini",
    "risotto", "sardinya", "spaghetti alla carbonara", "sütlaç", "köpekbalığı",
)
ALTERNATIVES = ("or", "veya", "olabilir", "muhtemelen", "belki", "sanırım", "gibi", "gibidir", "benzeri")
LIST_TOKENS = ("and", "ve")
LIST_SEPARATORS = (",", ";", "+", "&", "|", "/")

# Separate OOD evaluation labels. The ID matcher never consults this dictionary.
OOD_EVALUATION = {
    "caesar_salad": ("caesar salad", "caesar salatası", "sezar salatası"),
    "french_fries": ("french fries", "fries", "patates kızartması", "pommes frites", "pomfrit"),
    "hamburger": ("hamburger", "hamburgers"),
    "hot_dog": ("hot dog", "hot dogs", "hotdog", "sosisli ekmek", "sosisli sandviç"),
    "lasagna": ("lasagna", "lasagne", "lazanya"),
    "pizza": ("pizza", "pepperoni pizza", "pepperoni pizzası", "peperonlu pizza",
              "peperonci pizza", "peperonci pizzası"),
    "spaghetti_bolognese": ("spaghetti bolognese", "bolonez soslu spagetti", "bolognese spaghetti"),
    "sushi": ("sushi", "suşi"),
    "tacos": ("taco", "tacos", "takos"),
    "waffles": ("waffle", "waffles", "vafıl"),
}


def inverse_aliases(groups: dict) -> dict:
    table = {}
    for label, aliases in groups.items():
        for alias in aliases:
            key = normalize(alias)
            if not key or (key in table and table[key] != label):
                raise ValueError(f"Çakışan etiket kuralı: {alias}")
            table[key] = label
    return table


EXTRA_ALIASES = inverse_aliases(NEW_ALIASES)
OOD_ALIASES = inverse_aliases(OOD_EVALUATION)
AMBIGUOUS_TERMS = frozenset(map(normalize, AMBIGUOUS))
GENERIC_TERMS = frozenset(map(normalize, GENERIC)) | (baseline.AMBIGUOUS_GENERIC_SET - AMBIGUOUS_TERMS)
OUTSIDE_TERMS = frozenset(map(normalize, OUTSIDE_NAMES))
INVALID_TERMS = frozenset(map(normalize, recognition._INVALID_NAMES))


@dataclass(frozen=True)
class Match:
    category: str
    label: str | None = None
    normalized: str = ""


def invalid_name(name) -> bool:
    return (
        not isinstance(name, str) or not 0 < len(name.strip()) <= recognition.MAX_FOOD_NAME_LENGTH
        or normalize(name) in INVALID_TERMS
        or any(unicodedata.category(char).startswith("C") for char in name)
    )


def classify(method: str, status: str, name, mobile_label: str) -> Match:
    if status in ("not_food", "uncertain"):
        return Match(status)
    if status != "predicted":
        return Match("invalid")
    if method == "production":
        if not isinstance(name, str) or not name.strip():
            return Match("invalid")
        match = baseline.match_ollama_to_25_classes(name, mobile_label)
        return Match("matched" if match.matched_class else match.kind.value,
                     match.matched_class, match.normalized_label)
    if method != "proposal":
        raise ValueError("Bilinmeyen eşleştirme yöntemi.")
    if invalid_name(name):
        return Match("invalid")
    norm = normalize(name)
    tokens = set(norm.split())
    if tokens.intersection(ALTERNATIVES) or " ya da " in f" {norm} ":
        return Match("ambiguous", normalized=norm)
    if any(separator in name for separator in LIST_SEPARATORS) or tokens.intersection(LIST_TOKENS):
        return Match("multiple", normalized=norm)
    if norm in AMBIGUOUS_TERMS:
        return Match("ambiguous", normalized=norm)
    if norm in GENERIC_TERMS:
        return Match("generic", normalized=norm)
    if norm in EXTRA_ALIASES:
        return Match("semantic_alias", EXTRA_ALIASES[norm], norm)
    if norm in baseline.ALIAS_TO_25_CLASS:
        label = baseline.ALIAS_TO_25_CLASS[norm]
        if name == label:
            category = "exact"
        elif norm == normalize(label):
            category = "normalized"
        else:
            category = "existing_alias"
        return Match(category, label, norm)
    return Match("outside" if norm in OUTSIDE_TERMS else "unmapped", normalized=norm)


def ood_prediction(status: str, name) -> str | None:
    if status == "predicted" and not invalid_name(name):
        return OOD_ALIASES.get(normalize(name))
    return None


def rule_manifest() -> dict:
    for alias, label in EXTRA_ALIASES.items():
        if (alias in AMBIGUOUS_TERMS | GENERIC_TERMS | OUTSIDE_TERMS
                or baseline.ALIAS_TO_25_CLASS.get(alias, label) != label):
            raise ValueError(f"Öneri mevcut kurallarla çakışıyor: {alias}")
    rules = {
        "version": RULE_VERSION, "source_sha256": file_sha256(Path(__file__)),
        "production_matcher_sha256": file_sha256(Path(baseline.__file__)),
        "recognition_sha256": file_sha256(Path(recognition.__file__)),
        "production_aliases": baseline.ALIAS_TO_25_CLASS, "added_aliases": EXTRA_ALIASES,
        "ambiguous": sorted(AMBIGUOUS_TERMS), "generic": sorted(GENERIC_TERMS),
        "outside": sorted(OUTSIDE_TERMS), "ood_evaluation_only": OOD_ALIASES,
    }
    return {"rules": rules, "sha256": bytes_sha256(canonical_json(rules))}


def freeze(path: Path) -> dict:
    manifest = rule_manifest()
    content = canonical_json(manifest)
    # Exclusive creation preserves the first snapshot across later runs.
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(content)
    except FileExistsError:
        if path.read_bytes() != content:
            raise ValueError("Dondurulmuş kural manifesti farklı. Değerlendirme durduruldu.")
    return manifest


def require_frozen(path: Path) -> dict:
    manifest = rule_manifest()
    if path.read_bytes() != canonical_json(manifest):
        raise ValueError("Dondurulmuş kural manifesti doğrulanamadı.")
    return manifest


def load_pairs(cache: Path, split: str, samples: list) -> tuple[list, dict]:
    if split not in SPLITS or any(sample.split != split for sample in samples):
        raise ValueError("Bölüm uyuşmazlığı.")
    models, fingerprints = {}, {}
    expected_ids = {sample.record_id for sample in samples}
    if len(expected_ids) != len(samples):
        raise ValueError("İndekste yinelenen kimlik var.")
    for engine in ("mobilenet", "ollama"):
        directory = checked_path(cache, f"{split}/{engine}")
        dirs = [p.name for p in directory.iterdir() if p.is_dir()]
        if len(dirs) != 1 or not is_valid_sha256_hex(dirs[0]):
            raise ValueError(f"{split}/{engine}: tek parmak izi bekleniyor.")
        fingerprint = fingerprints[engine] = dirs[0]
        location = checked_path(directory, fingerprint)
        successful_files = {p.name for p in location.glob("*.json") if not p.name.endswith(".error.json")}
        expected_files = {f"{bytes_sha256(rid.encode())}.json" for rid in expected_ids}
        if successful_files != expected_files:
            raise ValueError(f"{split}/{engine}: eksik veya fazladan tahmin dosyası.")
        model_id = "mobilenetv3_small_25class" if engine == "mobilenet" else recognition.OLLAMA_MODEL
        by_id = models[engine] = {}
        for sample in samples:
            filename = f"{bytes_sha256(sample.record_id.encode())}.json"
            envelope = json.loads(checked_path(location, filename).read_bytes())
            body = envelope["record"]
            identity, result = body["identity"], body["result"]
            if (
                envelope["sha256"] != bytes_sha256(canonical_json(body))
                or identity["record_id"] != sample.record_id or identity["split"] != split
                or identity["kind"] != sample.kind or identity["expected_label"] != sample.label
                or identity["index_sha256"] != sample.image_sha256
                or identity["rgb_or_ood_sha256"] != sample.rgb_sha256
                or identity["engine"] != engine or identity["config_fingerprint"] != fingerprint
                or bytes_sha256(canonical_json(identity["config"])) != fingerprint
                or identity["config"]["model_id"] != model_id
                or not is_valid_sha256_hex(identity["image_sha256"])
                or not is_valid_sha256_hex(body["processed_sha256"])
                or not valid_result(engine, result)
            ):
                raise ValueError(f"{split}/{engine}/{sample.record_id}: geçersiz kayıt.")
            by_id[sample.record_id] = (identity["image_sha256"], body["processed_sha256"], result)
    pairs = []
    for sample in samples:
        mobile = models["mobilenet"][sample.record_id]
        ollama = models["ollama"][sample.record_id]
        if mobile[:2] != ollama[:2]:
            raise ValueError(f"{split}/{sample.record_id}: görsel hash eşleşmesi yok.")
        pairs.append((sample.kind, sample.label, mobile[2]["label"], ollama[2]["status"], ollama[2]["label"]))
    return pairs, fingerprints


def ratio(numerator: int, denominator: int) -> dict:
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def analyze(pairs: list, method: str) -> dict:
    groups = {kind: Counter() for kind in ("ID", "OOD", "NON_FOOD")}
    categories = {kind: Counter() for kind in groups}
    disagreement = Counter()
    unresolved = Counter()
    for kind, truth, mobile, status, name in pairs:
        match = classify(method, status, name, mobile)
        counts = groups[kind]
        categories[kind][match.category] += 1
        counts["total"] += 1
        counts["raw_food"] += status == "predicted"
        counts["not_food"] += status == "not_food"
        counts["matched"] += match.label is not None
        if kind == "OOD":
            label = ood_prediction(status, name)
            counts["ood_dict_covered"] += label is not None
            counts["ood_dict_correct"] += label == truth
        if match.label is None:
            if kind == "ID" and status == "predicted":
                unresolved[(match.category, match.normalized)] += 1
            continue
        correct = kind == "ID" and match.label == truth
        counts["correct"] += correct
        if match.label == mobile:
            counts["agreed"] += 1
            counts["agreed_correct"] += correct
        else:
            counts["disagreed"] += 1
            disagreement[(kind, mobile, match.label)] += 1

    def summary(kind: str, counts: Counter) -> dict:
        total, accepted = counts["total"], counts["matched"]
        metrics = {
            "matched_25": ratio(accepted, total),
            "agreement": ratio(counts["agreed"], total),
            "disagreement": ratio(counts["disagreed"], total),
            "raw_food": ratio(counts["raw_food"], total),
            "not_food": ratio(counts["not_food"], total),
        }
        if kind == "ID":
            metrics.update({
                "overall_accuracy": ratio(counts["correct"], total),
                "accepted_accuracy": ratio(counts["correct"], accepted),
                "accepted_wrong": ratio(accepted - counts["correct"], total),
                "rejected": ratio(total - accepted, total),
                "agreement_accuracy": ratio(counts["agreed_correct"], counts["agreed"]),
            })
        if kind == "OOD":
            metrics["ood_dictionary_accuracy"] = ratio(counts["ood_dict_correct"], total)
            metrics["ood_dictionary_coverage"] = ratio(counts["ood_dict_covered"], total)
        return {"counts_by_category": dict(sorted(categories[kind].items())), **metrics}

    def frequent(counts: Counter) -> list:
        return [{"pattern": list(pattern), "count": count}
                for pattern, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:10]]

    agreements = sum(group["agreed"] for group in groups.values())
    total = sum(group["total"] for group in groups.values())
    return {
        "by_kind": {kind: summary(kind, counts) for kind, counts in groups.items()},
        "total_agreement": ratio(agreements, total),
        "total_agreement_accuracy": ratio(groups["ID"]["agreed_correct"], agreements),
        "total_disagreement": ratio(sum(group["disagreed"] for group in groups.values()), total),
        "frequent_disagreements": frequent(disagreement), "frequent_id_unmapped": frequent(unresolved),
    }


def format_rate(value: dict) -> str:
    fraction = f"{value['numerator']}/{value['denominator']}"
    return f"{fraction} (%{100 * value['rate']:.2f})" if value["rate"] is not None else f"{fraction} (tanımsız)"


def markdown_report(results: dict) -> str:
    rows = [
        "# 4C.2 Ollama etiket normalizasyonu ve model eşleştirmesi", "",
        f"- Kural sürümü `{results['rule_version']}`",
        f"- Dondurulmuş kuralların SHA-256 özeti `{results['rule_sha256']}`", "",
        "Mevcut yöntem backend'deki gerçek etiket eşleştiricisini kullanır. Öneri, tam ifadeler "
        "için sınırlı bir Türkçe ve İngilizce eş anlamlı listesi ekler. Genel, çoklu, belirsiz, "
        "bilinen sınıf dışı ve çözümlenemeyen yanıtlar ayrı sayılır. Türkçe karakter, boşluk, "
        "alt çizgi ve harf büyüklüğü normalizasyonu mevcut koddan gelir.",
        "",
        "`kebap` veri etiketinde geniş bir sınıftır ve mevcut üretim sözlüğü `kebab` "
        "karşılığını kabul eder. Öneri bu tam eşleşmeyi korur. Yeni alt tür eşleşmesi eklenmedi. "
        "`dolma` ve `sarma` belirsiz, `pepperoni pizza` sınıf dışı, `turkish food` ve "
        "`food` genel yanıttır. Liste ve bağlaç kontrolleri ihtiyatlıdır.",
        "",
        "Toplam ID doğruluğunda payda tüm ID örnekleridir. Kabul edilen doğrulukta payda "
        "bir sınıfa eşlenen ID örnekleridir. 25 sınıfa eşleme oranı ID için kapsama, OOD ve "
        "Non-Food için yanlış kabul ölçüsüdür. Yemek kabulü, Ollama'nın ham `predicted` "
        "durumudur. `not_food` tespit oranı tüm Non-Food örneklerini payda alır. "
        "Tüm veri üzerindeki birleşme doğruluğunda OOD ve Non-Food birleşmeleri hatadır.",
        "",
        "OOD yemeklerinin doğruluğu ayrı bir sabit sözlükle ölçülür. Kapsanmayan adlar toplam "
        "OOD doğruluğunun paydasında kalır. Bu sözlük 25 sınıf eşlemesine katılmaz. "
        "`dev_val` geliştirme doğrulama kümesidir.",
    ]
    metrics = (
        ("ID", "overall_accuracy", "ID doğru / tüm ID"),
        ("ID", "accepted_wrong", "ID yanlış sınıfa eşleme / tüm ID"),
        ("ID", "rejected", "ID reddedilen / tüm ID"),
        ("ID", "accepted_accuracy", "ID doğru / kabul edilen ID"),
        ("ID", "matched_25", "ID kapsama"),
        ("ID", "agreement", "ID aynı sınıfta birleşme"),
        ("ID", "agreement_accuracy", "ID birleşme doğruluğu"),
        ("ID", "disagreement", "ID farklı sınıflar"),
        ("OOD", "matched_25", "OOD yanlış 25 sınıf eşleşmesi"),
        ("OOD", "ood_dictionary_accuracy", "OOD ayrı sözlük doğruluğu"),
        ("OOD", "ood_dictionary_coverage", "OOD ayrı sözlük kapsamı"),
        ("NON_FOOD", "raw_food", "Non-Food yanlış yemek kabulü"),
        ("NON_FOOD", "matched_25", "Non-Food yanlış 25 sınıf eşleşmesi"),
        ("NON_FOOD", "not_food", "Non-Food gerçek not_food tespiti"),
        (None, "total_agreement", "Tüm görsellerde birleşme"),
        (None, "total_agreement_accuracy", "Tüm görsellerde birleşme doğruluğu"),
        (None, "total_disagreement", "Tüm görsellerde farklı sınıflar"),
    )
    for split, comparison in results["splits"].items():
        rows += ["", f"## {split}", "", "| Ölçüt | Mevcut | Öneri |", "|---|---:|---:|"]
        for kind, key, label in metrics:
            values = [entry["by_kind"][kind][key] if kind else entry[key] for entry in comparison.values()]
            rows.append(f"| {label} | " + " | ".join(map(format_rate, values)) + " |")
        for method, entry in comparison.items():
            rows += ["", f"### {method}", "",
                     "| Veri türü | Yanıt kategorileri (sayı) |", "|---|---|"]
            for kind, group in entry["by_kind"].items():
                counts = ", ".join(f"{category} {number}" for category, number in group["counts_by_category"].items())
                rows.append(f"| {kind} | {counts} |")
            for key, label in (
                ("frequent_disagreements", "Sık model uyuşmazlıkları (veri türü, MobileNet, Ollama)"),
                ("frequent_id_unmapped", "Sık çözümlenemeyen ID yanıtları (kategori, ad)"),
            ):
                rows += ["", label, ""]
                for item in entry[key]:
                    pattern = " → ".join(value.replace("`", "'").replace("\n", " ") for value in item["pattern"])
                    rows.append(f"- `{pattern}` ({item['count']})")
    rows += ["", "Sonuçlar, sabit sözlüklerin kapsadığı ifadeler ve mevcut geliştirme örnekleriyle sınırlıdır. "
             "Birleşme ölçümleri model etiketlerini karşılaştırır. Üretim hibrit kararının uçtan uca "
             "performansı veya bilinmeyen yemek tespiti bu çalışmada ölçülmedi.", "",
             "[Sayısal sonuçlar](results.json) · [Dondurulmuş kural manifesti](frozen_rules.json)", ""]
    return "\n".join(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "evaluate"))
    args = parser.parse_args(argv)
    try:
        root = checked_path(OUTPUTS_DIR.parent, "outputs/ollama_label_matching")
        frozen_path = checked_path(root, "frozen_rules.json")
        if args.command == "freeze":
            print(freeze(frozen_path)["sha256"])
            return 0
        manifest = require_frozen(frozen_path)
        # No index or prediction is read until the frozen source has been verified.
        indices = load_indices()
        cache = checked_path(OUTPUTS_DIR.parent, "outputs/hybrid_calibration_cache")
        results = {"rule_version": RULE_VERSION, "rule_sha256": manifest["sha256"],
                   "source_cache_fingerprints": {}, "splits": {}}
        for split in SPLITS:
            pairs, fingerprints = load_pairs(cache, split, indices[split])
            results["source_cache_fingerprints"][split] = fingerprints
            results["splits"][split] = {method: analyze(pairs, method) for method in ("production", "proposal")}
        for name, content in (
            ("results.json", (json.dumps(results, ensure_ascii=False, indent=2) + "\n").encode("utf-8")),
            ("report.md", markdown_report(results).encode("utf-8")),
        ):
            atomic_write(checked_path(root, name), content)
        return 0
    except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Eşleştirme analizi başarısız: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
