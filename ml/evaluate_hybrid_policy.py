"""Evaluate a predeclared family of hybrid policies on cached model outputs."""

from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

import analyze_ollama_label_matching as matching
from calibrate_mobilenet_confidence import centered_logits, log_softmax
from calibrate_mobilenet_energy import two_panel_svg
from collect_hybrid_calibration import (
    BACKEND, EXPECTED_25_CLASSES, EXPECTED_OOD_CATEGORIES, OUTPUTS_DIR, atomic_write,
    bytes_sha256, canonical_json, checked_path, file_sha256, load_indices,
)

production = matching.baseline
REFERENCES = ("mobilenet_only", "ollama_only", "current_hybrid")
GROUPS = ("ID", "near_ood", "far_ood", "NON_FOOD")
# Evaluation only. Keep the same dictionaries for every system. The decision
# function receives no ground-truth class, group or evaluation alias.
ID_EVALUATION_TERMS = {
    "asure": ("aşure tatlısı", "Noah's pudding"),
    "biber_dolmasi": ("biber dolma", "dolma biber"),
    "cig_kofte": ("çiğköfte", "çiğ köftesi"),
    "enginar": ("enginar yemeği", "zeytinyağlı enginar"),
    "et_sote": ("et sotesi", "etsote"),
    "hamsi": ("hamsi tava", "hamsi balığı", "fried anchovies"),
    "hunkar_begendi": ("hunkarbegendi",),
    "icli_kofte": ("içliköfte",),
    "ispanak": ("ıspanak yemeği",),
    "izmir_kofte": ("izmir köftesi",),
    "kebap": ("kebab",),
    "kuru_fasulye": ("kurufasulye",),
    "lokum": ("Türk lokumu", "Türk lokum", "Turkish delight"),
    "mucver": ("kabak mücveri", "kabak mücver"),
    "simit": ("Türk simidi",),
    "taze_fasulye": ("yeşil fasulye", "zeytinyağlı taze fasulye"),
    "yaprak_sarma": ("yaprak sarması", "zeytinyağlı yaprak sarma", "zeytinyağlı yaprak sarması",
                     "asma yaprağı sarması", "yaprak dolması", "yaprak dolma",
                     "stuffed grape leaves", "stuffed vine leaves"),
}
ID_EVAL = matching.inverse_aliases({
    label: (label, production.DISPLAY_NAMES[label], *ID_EVALUATION_TERMS.get(label, ()))
    for label in EXPECTED_25_CLASSES
})
OOD_EVAL = matching.inverse_aliases(matching.OOD_EVALUATION)


@dataclass(frozen=True)
class Policy:
    name: str
    energy: float | None = None
    confidence_kind: str | None = None
    confidence_min: float | None = None


@dataclass(frozen=True)
class Decision:
    status: str
    label: str | None
    branch: str
    confidence: float | None = None


@dataclass(frozen=True)
class Case:
    group: str
    truth: str
    mobile: production.ValidatedMobileNetOutput
    calibrated_msp: float
    ollama_status: str
    ollama_name: str | None


def candidates(energy: dict) -> list[Policy]:
    points = ("id95", "id90", "id85", "id80", "balanced")
    return [
        Policy("alias_consensus"),
        *(Policy(f"outside_{point}", energy[point]) for point in points),
        *(Policy(f"{kind}_{int(limit*100)}", energy["id90"], kind, limit)
          for kind in ("raw", "calibrated") for limit in (0.80, 0.90, 0.95)),
    ]


def as_decision(value, branch: str) -> Decision:
    return Decision(value.status, value.food_name if value.status == "predicted" else None,
                    branch, value.confidence if value.confidence_measured else None)


def decide(policy: Policy, mobile, calibrated_msp: float, status: str, name) -> Decision:
    """Only model outputs enter the decision. Ground truth is used in evaluate()."""
    if policy.name == "mobilenet_only":
        if mobile is None:
            return Decision("error", None, "mobile_error")
        return Decision("predicted", mobile.predicted_class, "mobile_only", mobile.confidence)
    ollama = production._ollama_result_to_decision({"status": status, "food_name": name})
    if policy.name == "ollama_only" or ollama.status != "predicted":
        return as_decision(ollama, "ollama_" + ollama.status)
    if mobile is None:
        return Decision("error", None, "mobile_error")
    name = ollama.food_name
    if policy.name == "current_hybrid":
        match = production.match_ollama_to_25_classes(name, mobile.predicted_class)
        branch = {
            production.LabelMatchKind.EXACT_SAME_CLASS: "S6_agreement",
            production.LabelMatchKind.EXACT_DIFFERENT_CLASS: "S7_disagreement",
            production.LabelMatchKind.AMBIGUOUS_OR_GENERIC: "S8_generic",
            production.LabelMatchKind.UNLISTED_FOOD_LABEL: "S9a_unlisted",
        }[match.kind]
        return as_decision(production.reconcile_predictions(name, mobile), branch)

    match = matching.classify("proposal", "predicted", name, mobile.predicted_class)
    if match.label == mobile.predicted_class:
        return Decision("predicted", match.label, "agreement", mobile.confidence)
    if match.label is not None:
        return Decision("uncertain", None, "disagreement")
    if match.category == "invalid":
        return Decision("error", None, "invalid_label")
    if policy.energy is not None and match.category == "outside" and mobile.energy_score < policy.energy:
        return Decision("predicted", name, "outside_below_energy")
    if policy.confidence_kind and match.category == "unmapped" and mobile.energy_score >= policy.energy:
        confidence = mobile.confidence if policy.confidence_kind == "raw" else calibrated_msp
        if confidence >= policy.confidence_min:
            return Decision("predicted", mobile.predicted_class, "mobile_supported_by_scores", confidence)
    return Decision("uncertain", None, match.category)


def production_mobile(result: dict):
    top3 = [
        {"rank": index, "class_name": item["label"], "display_name": production.DISPLAY_NAMES[item["label"]],
         "confidence": round(item["probability"], 4)}
        for index, item in enumerate(result["top3"], start=1)
    ]
    return production.validate_mobilenet_output({
        "predicted_class": result["label"], "display_name": production.DISPLAY_NAMES[result["label"]],
        "confidence": top3[0]["confidence"], "energy_score": round(result["energy_score"], 4),
        "top3_predictions": top3,
    })


def load_cases(cache: Path, split: str, samples: list, temperature: float) -> tuple[list[Case], dict]:
    pairs, fingerprints = matching.load_pairs(cache, split, samples)
    cases = []
    directory = checked_path(cache, f"{split}/mobilenet/{fingerprints['mobilenet']}")
    for sample, (kind, truth, mobile_label, status, name) in zip(samples, pairs, strict=True):
        stem = bytes_sha256(sample.record_id.encode())
        envelope = json.loads(checked_path(directory, f"{stem}.json").read_bytes())
        body = envelope["record"]
        result = body["result"]
        if (envelope["sha256"] != bytes_sha256(canonical_json(body))
                or body["identity"]["record_id"] != sample.record_id or result["label"] != mobile_label):
            raise ValueError(f"{split}/{sample.record_id}: MobileNet kaydı eşleşmiyor.")
        logits = np.array([[result["logits"][label] for label in EXPECTED_25_CLASSES]])
        confidence = float(np.exp(log_softmax(centered_logits(logits), temperature)).max())
        group = EXPECTED_OOD_CATEGORIES[truth] if kind == "OOD" else kind
        cases.append(Case(group, truth, production_mobile(result), confidence, status, name))
    return cases, fingerprints


def ratio(numerator: int, denominator: int) -> dict:
    return matching.ratio(numerator, denominator)


def evaluate(cases: list[Case], policy: Policy) -> dict:
    groups = {group: Counter() for group in GROUPS}
    branches = {}
    unverified_names = Counter()
    for case in cases:
        decision = decide(policy, case.mobile, case.calibrated_msp, case.ollama_status, case.ollama_name)
        counts = groups[case.group]
        counts["total"] += 1
        counts[decision.status] += 1
        branch = branches.setdefault(decision.branch, Counter())
        branch[case.group] += 1
        if decision.status != "predicted":
            continue
        name = matching.normalize(decision.label)
        label = ID_EVAL.get(name) or OOD_EVAL.get(name)
        if case.group != "NON_FOOD" and label == case.truth:
            counts["correct_food"] += 1
        elif case.group != "NON_FOOD" and label is None:
            counts["unverified_food"] += 1
            unverified_names[name] += 1
        else:
            counts["known_wrong_food"] += 1

    def summarize(counts: Counter) -> dict:
        n, predicted, correct = counts["total"], counts["predicted"], counts["correct_food"]
        return {
            "counts": {key: counts[key] for key in (
                "total", "predicted", "correct_food", "known_wrong_food", "unverified_food",
                "uncertain", "not_food", "error",
            )},
            "correct_food": ratio(correct, n),
            "accepted_accuracy": ratio(correct, predicted),
            "coverage": ratio(predicted, n),
            "wrong_or_unverified": ratio(predicted - correct, n),
            "uncertain": ratio(counts["uncertain"], n),
        }

    total = sum(groups.values(), Counter())
    ood = groups["near_ood"] + groups["far_ood"]
    nonfood = groups["NON_FOOD"]
    return {
        "overall": summarize(total),
        "groups": {**{key: summarize(counts) for key, counts in groups.items()}, "OOD": summarize(ood)},
        "non_food_detected": ratio(nonfood["not_food"], nonfood["total"]),
        "non_food_false_accept": ratio(nonfood["predicted"], nonfood["total"]),
        "decision_branches": {key: dict(sorted(counts.items())) for key, counts in sorted(branches.items())},
        "unverified_names": dict(sorted(unverified_names.items())),
    }


def select_policy(split: str, policies: list[Policy], metrics: dict) -> tuple[Policy, bool]:
    if split != "dev_cal":
        raise ValueError("Politika seçimi yalnızca dev_cal üzerinde yapılabilir.")
    baseline = metrics["current_hybrid"]["non_food_false_accept"]["numerator"]
    eligible = [p for p in policies if metrics[p.name]["non_food_false_accept"]["numerator"] <= baseline]
    if not eligible:
        return Policy("current_hybrid"), False

    def exact(value):
        return Fraction(value["numerator"], value["denominator"] or 1)

    def priority(policy):
        item = metrics[policy.name]
        precision = exact(item["overall"]["accepted_accuracy"])
        meets_target = precision >= Fraction(9, 10)
        coverage = sum(exact(item["groups"][group]["correct_food"]) for group in ("ID", "OOD")) / 2
        first, second = (coverage, precision) if meets_target else (precision, coverage)
        return (-meets_target, -first, -second, item["overall"]["counts"]["uncertain"], policy.name)

    chosen = min(eligible, key=priority)
    return chosen, exact(metrics[chosen.name]["overall"]["accepted_accuracy"]) >= Fraction(9, 10)


def frozen_write(path: Path, payload: dict) -> str:
    sha = bytes_sha256(canonical_json(payload))
    data = canonical_json({"sha256": sha, "configuration": payload})
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f"{path.name}: dondurulmuş yapılandırma değişti.")
    return sha


def report_markdown(result: dict) -> str:
    chosen = result["selected"]
    rows = [
        "# 4D.1 Çevrimdışı hibrit karar politikası", "",
        f"- Seçilen politika: {chosen['name']}",
        f"- Enerji eşiği: {chosen['energy']}",
        f"- Güven türü ve eşiği: {chosen['confidence_kind']} / {chosen['confidence_min']}",
        f"- dev_cal %90 kabul doğruluğu hedefi karşılandı: {result['target_met']}",
        f"- Seçim SHA-256: {result['selection_sha256']}", "",
        "Adaylar ve seçim kuralı değerlendirmeden önce donduruldu. Non-Food yanlış kabulleri mevcut "
        "hibritten fazla olan adaylar elendi. Kabul doğruluğu en az %90 olan adaylar arasından ID ve OOD "
        "doğru kapsamasının aritmetik ortalaması en yüksek aday seçildi. Eşitlikte kabul doğruluğu, "
        "daha az belirsizlik ve politika adı kullanıldı. Hedefi geçen aday yoksa önce kabul doğruluğu "
        "kullanılır. Güvenlik filtresini geçen aday yoksa mevcut hibrit korunur.",
        "",
        "Üç referans MobileNet-only, Ollama-only ve enerji eşiği kapalı mevcut hibrittir. "
        "Mevcut hibrit kararları backend doğrulayıcısı ve uzlaştırmasıyla yeniden oynatıldı. "
        "Dört ondalığa yuvarlanan enerji ve ham MSP, önbellekteki sayılardan yeniden oluşturuldu. "
        "Canlı PyTorch float32 işlemlerinin yuvarlama sınırlarında veya tam eşit logitlerde fark olabilir. "
        "Simülasyon görsel işleme, servis zamanlaması, HTTP taşıma hataları, besin sorgusu veya "
        "servis yokluğunda canlı fallback davranışını kapsamaz.",
        "",
        "Öneriler 4C.2 eşleştiricisini kullanır. Uzlaşma kabul edilir, iki ayrı bilinen sınıfın çelişkisi "
        "belirsiz kalır. Sınıf dışı adaylar, yalnızca açıkça listelenmiş özgül adlarda ve enerji eşikten "
        "küçükse açılır. Ham veya kalibre MSP adayları ek olarak çözümlenemeyen tekil adlarda, enerji "
        "id90 sınırına eşit veya üstünde ve MSP 0,80, 0,90 ya da 0,95 sınırını karşılıyorsa MobileNet "
        "etiketini verir. Genel, çoklu ve belirsiz adlar bu dala girmez. Ollama not_food, uncertain ve "
        "error durumları önceliklidir.",
        "",
        "Bütün sistemler için ayrı ve sabit değerlendirme sözlükleri kullanıldı. Yemek görselinde "
        "reddetme, doğru yemek tanıma sayılmadı. Sözlükte doğrulanamayan tahminler kabul doğruluğunun "
        "paydasında kaldı ve ayrı sayıldı. Non-Food üstündeki yemek tahminleri yanlış kabul sayıldı.",
    ]
    fmt = matching.format_rate
    for split, metrics in result["splits"].items():
        rows += ["", f"## {split}", "",
                 "| Sistem | ID doğru | OOD doğru | Near doğru | Far doğru | Non-Food tespit | Non-Food yanlış kabul | "
                 "Kabul doğruluğu | Kapsama | Yanlış veya doğrulanamayan | Belirsiz |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, item in metrics.items():
            group, overall = item["groups"], item["overall"]
            cells = [group[g]["correct_food"] for g in ("ID", "OOD", "near_ood", "far_ood")]
            cells += [item["non_food_detected"], item["non_food_false_accept"], overall["accepted_accuracy"],
                      overall["coverage"], overall["wrong_or_unverified"], overall["uncertain"]]
            rows.append(f"| {name} | " + " | ".join(map(fmt, cells)) + " |")
        rows += ["", "| Sistem | Doğru yemek | Bilinen yanlış | Doğrulanamayan | Belirsiz | not_food | Hata |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for name, item in metrics.items():
            counts = item["overall"]["counts"]
            cells = [counts[k] for k in ("correct_food", "known_wrong_food", "unverified_food", "uncertain", "not_food", "error")]
            rows.append(f"| {name} | " + " | ".join(map(str, cells)) + " |")
        rows += ["", "Karar dalı dağılımları ve doğrulanamayan adlar JSON dosyasında saklandı."]
    rows += ["", "dev_val geliştirme doğrulama kümesidir ve önceki özetleri incelenmiştir. "
             "Sözlük kapsamı ölçülen doğruluğu etkiler. Üretimden önce dondurulmuş politika için "
             "ayrı yapılandırma, model skoru aktarımı, güvenli etiket dalları ve API regresyonları gerekir.", ""]
    return "\n".join(rows)


def make_plots(result: dict) -> dict:
    fields = (
        ("accuracy.svg", "Doğru tanıma ve kabul doğruluğu", "1 ID · 2 Near · 3 Far · 4 Kabul doğruluğu", 4),
        ("outcomes.svg", "Karar sonuçlarının oranı", "1 Kapsama · 2 Yanlış/Doğrulanamayan · 3 Belirsiz · 4 Non-Food yanlış kabul", 4),
    )
    artifacts = {}
    for filename, title, xlabel, length in fields:
        panels = {}
        for split, matrix in result["splits"].items():
            series = []
            for name in dict.fromkeys((*REFERENCES, result["selected"]["name"])):
                item = matrix[name]
                overall = item["overall"]
                if filename == "accuracy.svg":
                    values = [item["groups"][g]["correct_food"]["rate"] for g in ("ID", "near_ood", "far_ood")]
                    values += [overall["accepted_accuracy"]["rate"]]
                else:
                    values = [overall[key]["rate"] for key in ("coverage", "wrong_or_unverified", "uncertain")]
                    values += [item["non_food_false_accept"]["rate"]]
                series.append((name, range(1, length + 1), [v if v is not None else 0 for v in values]))
            panels[split] = series
        artifacts[filename] = two_panel_svg(title, xlabel, "Oran", panels, (1, length), (0, 1))
    return artifacts


def run() -> dict:
    output = checked_path(OUTPUTS_DIR.parent, "outputs/hybrid_policy_offline")
    energy_path = checked_path(OUTPUTS_DIR.parent, "outputs/mobilenet_energy_ood/frozen_thresholds.json")
    labels_path = checked_path(OUTPUTS_DIR.parent, "outputs/ollama_label_matching/frozen_rules.json")
    energy = json.loads(energy_path.read_bytes())
    labels = matching.require_frozen(labels_path)
    source = energy["selection"]
    if bytes_sha256(canonical_json(source)) != energy["sha256"] or source["fit_split"] != "dev_cal":
        raise ValueError("4C.3 eşik manifesti geçersiz.")
    temperature = source["temperature"]
    energy_values = source["thresholds"]["energy"]
    if not np.isfinite([temperature, *energy_values.values()]).all() or temperature <= 0:
        raise ValueError("Geçersiz kalibrasyon parametresi.")
    proposal = candidates(energy_values)
    policies = [*(Policy(name) for name in REFERENCES), *proposal]
    pre_sha = frozen_write(checked_path(output, "preregistered_policies.json"), {
        "source_sha256": file_sha256(Path(__file__)),
        "production_sources": {name: file_sha256(BACKEND / name) for name in (
            "app/services/hybrid_food_analyzer.py", "app/services/food_classifier.py",
            "app/services/food_recognition.py", "app/models/schemas.py", "app/routers/food.py",
        )},
        "threshold_manifest_sha256": energy["sha256"], "label_manifest_sha256": labels["sha256"],
        "fit_split": "dev_cal", "accepted_accuracy_target": "9/10",
        "selection_rule": ("nonfood_false_accept_at_most_current; prioritize_target, then balanced_ID_OOD_correct_coverage,"
                           "precision, fewer_uncertain, name; if none_meets_target swap coverage_and_precision;"
                           "if none_safe keep_current"),
        "id_evaluation_only": ID_EVAL, "ood_evaluation_only": OOD_EVAL,
        "policies": [asdict(policy) for policy in policies],
    })
    indices = load_indices()
    cache = checked_path(OUTPUTS_DIR.parent, "outputs/hybrid_calibration_cache")
    cal, cal_source = load_cases(cache, "dev_cal", indices["dev_cal"], temperature)
    if cal_source["mobilenet"] != source["cache_fingerprint"]:
        raise ValueError("Kalibrasyon MobileNet önbelleği kaynak manifestle uyuşmuyor.")
    cal_metrics = {policy.name: evaluate(cal, policy) for policy in policies}
    chosen, target_met = select_policy("dev_cal", proposal, cal_metrics)
    selected_configuration = {
        "preregistered_sha256": pre_sha, "selected": asdict(chosen), "fit_split": "dev_cal",
        "cache_fingerprints": cal_source, "temperature": temperature, "target_met": target_met,
    }
    selected_sha = frozen_write(checked_path(output, "frozen_policy.json"), selected_configuration)
    val, val_source = load_cases(cache, "dev_val", indices["dev_val"], temperature)
    if cal_source != val_source:
        raise ValueError("Model önbellek parmak izleri iki bölümde uyuşmuyor.")
    result = {
        **selected_configuration, "selection_sha256": selected_sha,
        "splits": {"dev_cal": cal_metrics, "dev_val": {policy.name: evaluate(val, policy) for policy in policies}},
    }
    artifacts = {
        "results.json": (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(),
        "report.md": report_markdown(result).encode(),
        **make_plots(result),
    }
    for name, content in artifacts.items():
        atomic_write(checked_path(output, name), content)
    return result


def main() -> int:
    try:
        result = run()
        print(json.dumps({"selected": result["selected"], "target_met": result["target_met"],
                          "selection_sha256": result["selection_sha256"]}))
        return 0
    except (AssertionError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"Politika değerlendirmesi başarısız: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
