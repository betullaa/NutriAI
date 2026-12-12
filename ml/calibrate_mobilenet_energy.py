"""Offline ID/OOD separation and frozen operating points from cached logits."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from xml.sax.saxutils import escape

import numpy as np

from calibrate_mobilenet_confidence import centered_logits, log_softmax
from collect_hybrid_calibration import (
    EXPECTED_25_CLASSES, EXPECTED_OOD_CATEGORIES, OUTPUTS_DIR, atomic_write,
    bytes_sha256, canonical_json, checked_path, is_valid_sha256_hex, load_indices, valid_result,
)

SCORES = ("raw_msp", "calibrated_msp", "entropy", "energy")
POINTS = ("id95", "id90", "id85", "id80", "balanced")
GROUPS = ("ID", "near_ood", "far_ood", "NON_FOOD")
ACCEPTANCE_TARGETS = (95, 90, 85, 80)
COLORS = ("#2563eb", "#008678", "#bd4b13", "#7c3aed")
DIRECTIONS = {
    "raw_msp": "yüksek = ID",
    "calibrated_msp": "yüksek = ID",
    "entropy": "düşük = ID",
    "energy": "yüksek = ID",
}


@dataclass(frozen=True)
class DevelopmentScores:
    split: str
    groups: np.ndarray
    correct: np.ndarray
    values: dict[str, np.ndarray]


def compute_scores(logits: np.ndarray, energy: np.ndarray, temperature: float) -> dict:
    centered = centered_logits(logits)
    raw_log = log_softmax(centered, 1.0)
    scaled_log = log_softmax(centered, temperature)
    raw = np.exp(raw_log)
    return {
        "raw_msp": raw.max(axis=1),
        "calibrated_msp": np.exp(scaled_log).max(axis=1),
        "entropy": -(raw * raw_log).sum(axis=1),
        "energy": np.asarray(energy, dtype=np.float64),
    }


def load_scores(cache: Path, split: str, samples: list, temperature: float) -> tuple[DevelopmentScores, str]:
    if split not in ("dev_cal", "dev_val") or any(sample.split != split for sample in samples):
        raise ValueError("Önbellek bölüm etiketi uyuşmuyor.")
    parent = checked_path(cache, f"{split}/mobilenet")
    names = [p.name for p in parent.iterdir() if p.is_dir()]
    if len(names) != 1 or not is_valid_sha256_hex(names[0]):
        raise ValueError(f"{split}: bir MobileNet yapılandırma parmak izi bekleniyor.")
    fingerprint = names[0]
    directory = checked_path(parent, fingerprint)
    rows = [(sample, bytes_sha256(sample.record_id.encode()) + ".json") for sample in samples]
    expected_names = {filename for _, filename in rows}
    present_names = {p.name for p in directory.glob("*.json") if not p.name.endswith(".error.json")}
    if len(expected_names) != len(rows) or present_names != expected_names:
        raise ValueError(f"{split}: eksik, fazla veya yinelenen kayıt.")
    groups, correct, logits, energy = [], [], [], []
    for sample, filename in rows:
        try:
            envelope = json.loads(checked_path(directory, filename).read_bytes())
            body = envelope["record"]
            identity, result = body["identity"], body["result"]
            config = identity["config"]
            if (
                envelope["sha256"] != bytes_sha256(canonical_json(body))
                or identity["record_id"] != sample.record_id or identity["split"] != split
                or identity["kind"] != sample.kind or identity["expected_label"] != sample.label
                or identity["index_sha256"] != sample.image_sha256
                or identity["rgb_or_ood_sha256"] != sample.rgb_sha256
                or identity["engine"] != "mobilenet" or identity["config_fingerprint"] != fingerprint
                or bytes_sha256(canonical_json(config)) != fingerprint
                or config["model_id"] != "mobilenetv3_small_25class"
                or not is_valid_sha256_hex(config["checkpoint_sha256"])
                or not is_valid_sha256_hex(identity["image_sha256"])
                or not is_valid_sha256_hex(body["processed_sha256"])
                or not valid_result("mobilenet", result)
            ):
                raise ValueError("Kayıt kimliği veya sonucu geçersiz.")
            group = EXPECTED_OOD_CATEGORIES[sample.label] if sample.kind == "OOD" else sample.kind
            if group not in GROUPS:
                raise ValueError("Geçersiz örnek grubu.")
            groups.append(group)
            correct.append(sample.kind == "ID" and result["label"] == sample.label)
            logits.append([result["logits"][label] for label in EXPECTED_25_CLASSES])
            energy.append(result["energy_score"])
        except (KeyError, TypeError, ValueError, AttributeError, OSError, OverflowError) as exc:
            raise ValueError(f"{split}/{sample.record_id}: {exc}") from exc
    return DevelopmentScores(split, np.array(groups), np.array(correct),
                             compute_scores(np.array(logits), np.array(energy), temperature)), fingerprint


def orient(name: str, values: np.ndarray) -> np.ndarray:
    if name not in SCORES or not np.isfinite(values).all():
        raise ValueError("Geçersiz OOD skoru.")
    return -values if name == "entropy" else values


def detection_masks(data: DevelopmentScores) -> tuple[np.ndarray, np.ndarray]:
    return data.groups == "ID", np.isin(data.groups, ("near_ood", "far_ood"))


def ranked_counts(positive: np.ndarray, negative: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not len(positive) or not len(negative) or not np.isfinite(np.r_[positive, negative]).all():
        raise ValueError("Sonlu ID ve OOD skorları gerekiyor.")
    scores = np.r_[positive, negative]
    is_positive = np.r_[np.ones(len(positive), dtype=int), np.zeros(len(negative), dtype=int)]
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    tp = np.cumsum(is_positive[order])[ends]
    return sorted_scores[ends], tp, ends + 1 - tp


def pr_area(positive: np.ndarray, negative: np.ndarray) -> float:
    _, tp, fp = ranked_counts(positive, negative)
    return float(np.dot(np.diff(np.r_[0, tp]) / len(positive), tp / (tp + fp)))


def separability(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict:
    _, tp, fp = ranked_counts(id_scores, ood_scores)
    tpr = np.r_[0, tp] / len(id_scores)
    fpr = np.r_[0, fp] / len(ood_scores)
    first_95 = int(np.flatnonzero(100 * tp >= 95 * len(id_scores))[0])
    return {
        "auroc": float(np.dot(np.diff(fpr), (tpr[:-1] + tpr[1:]) / 2)),
        "aupr_id": pr_area(id_scores, ood_scores),
        "aupr_ood": pr_area(-ood_scores, -id_scores),
        "fpr95": fraction(int(fp[first_95]), len(ood_scores)),
        "fpr95_id_acceptance": fraction(int(tp[first_95]), len(id_scores)),
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }


def choose_thresholds(data: DevelopmentScores) -> dict:
    if data.split != "dev_cal":
        raise ValueError("Eşikler yalnızca dev_cal üzerinden seçilebilir.")
    id_mask, ood_mask = detection_masks(data)
    n_id, n_ood = int(id_mask.sum()), int(ood_mask.sum())
    choices = {}
    for name in SCORES:
        scores = orient(name, data.values[name])
        thresholds, tp, fp = ranked_counts(scores[id_mask], scores[ood_mask])
        # Scores are descending, so the first admissible group is the most restrictive.
        indices = {f"id{target}": int(np.flatnonzero(100 * tp >= target * n_id)[0])
                   for target in ACCEPTANCE_TARGETS}
        # BA numerator uses exact integer counts. A tie favors more ID coverage,
        # then the earlier, stricter threshold for identical counts.
        numerator = tp * n_ood + (n_ood - fp) * n_id
        best = np.flatnonzero(numerator == numerator.max())
        indices["balanced"] = int(best[np.argmax(tp[best])])
        choices[name] = {key: float(-thresholds[index] if name == "entropy" else thresholds[index])
                         for key, index in indices.items()}
    return choices


def fraction(num: int, den: int) -> dict:
    return {"count": num, "total": den, "rate": num / den if den else None}


def operating_point(data: DevelopmentScores, name: str, threshold: float, *, rounded_energy=False) -> dict:
    if not math.isfinite(threshold):
        raise ValueError("Eşik sonlu olmalı.")
    values = data.values[name]
    if rounded_energy:
        if name != "energy":
            raise ValueError("Backend yuvarlama kontrolü yalnızca enerji içindir.")
        values = np.array([round(float(value), 4) for value in values])
    bound = -threshold if name == "entropy" else threshold
    accept = orient(name, values) >= bound
    id_mask, ood_mask = detection_masks(data)
    masks = {"ID": id_mask, "OOD": ood_mask,
             **{group: data.groups == group for group in GROUPS if group != "ID"}}
    results = {}
    for group, mask in masks.items():
        total, accepted = int(mask.sum()), int((accept & mask).sum())
        results[group] = {"accept": fraction(accepted, total), "reject": fraction(total - accepted, total)}
    id_accepted = accept & id_mask
    n_correct = int((id_accepted & data.correct).sum())
    id_total = int(id_mask.sum())
    id_count = int(id_accepted.sum())
    results["ID"]["classification_accuracy_accepted"] = fraction(n_correct, id_count)
    results["ID"]["correct_and_accepted"] = fraction(n_correct, id_total)
    results["ID"]["incorrect_and_accepted"] = fraction(id_count - n_correct, id_total)
    return {"threshold": threshold, "groups": results,
            "balanced_accuracy": (results["ID"]["accept"]["rate"] + results["OOD"]["reject"]["rate"]) / 2}


def evaluate(data: DevelopmentScores, choices: dict) -> dict:
    id_mask, ood_mask = detection_masks(data)
    analyses = {}
    for name in SCORES:
        scores = orient(name, data.values[name])
        metrics = separability(scores[id_mask], scores[ood_mask])
        points = {}
        for point, threshold in choices[name].items():
            entry = operating_point(data, name, threshold)
            if name == "energy":
                rounded = operating_point(data, name, threshold, rounded_energy=True)
                entry["backend_rounded_groups"] = rounded["groups"]
                entry["backend_rounded_accept_delta"] = {
                    group: rounded["groups"][group]["accept"]["count"] - row["accept"]["count"]
                    for group, row in entry["groups"].items()
                }
            points[point] = entry
        analyses[name] = {"direction": DIRECTIONS[name], "separability": metrics, "frozen_points": points}
    return analyses


def two_panel_svg(title, xlabel, ylabel, panels, x_range, y_range) -> bytes:
    width, height, top = 370, 255, 75
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="990" height="440" viewBox="0 0 990 440" '
        'role="img" aria-labelledby="title">',
        f'<title id="title">{escape(title)}</title><rect width="990" height="440" fill="#fff"/>',
        '<g font-family="Arial,sans-serif" fill="#18263c">',
        f'<text x="77" y="28" font-size="20" font-weight="bold">{escape(title)}</text>',
        f'<text x="24" y="202" text-anchor="middle" transform="rotate(-90 24 202)">{escape(ylabel)}</text>',
    ]
    for (split, series), left in zip(panels.items(), (77, 567), strict=True):
        bottom = top + height
        right = left + width
        parts.append(f'<text x="{left}" y="59" font-weight="bold">{split}</text>')
        for i in range(6):
            share = i / 5
            x, y = left + width * share, bottom - height * share
            xv = x_range[0] + share * (x_range[1] - x_range[0])
            yv = y_range[0] + share * (y_range[1] - y_range[0])
            parts += [
                f'<path d="M{x},{top} V{bottom} M{left},{y} H{right}" stroke="#e0e7ef"/>',
                f'<text x="{x}" y="{bottom+19}" text-anchor="middle" font-size="11">{xv:.2f}</text>',
                f'<text x="{left-7}" y="{y+4}" text-anchor="end" font-size="11">{yv:.2f}</text>',
            ]
        parts += [
            f'<path d="M{left},{top} V{bottom} H{right}" fill="none" stroke="#45556a"/>',
            f'<text x="{left+width/2}" y="{bottom+41}" text-anchor="middle">{escape(xlabel)}</text>',
        ]
        for i, (label, xs, ys) in enumerate(series):
            color = COLORS[i % len(COLORS)]
            points = " ".join(
                f"{left+width*(x-x_range[0])/(x_range[1]-x_range[0]):.2f},"
                f"{bottom-height*(y-y_range[0])/(y_range[1]-y_range[0]):.2f}"
                for x, y in zip(xs, ys, strict=True)
            )
            legend_x, legend_y = left + (i % 2) * 185, 394 + (i // 2) * 21
            parts += [
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>',
                f'<path d="M{legend_x},{legend_y} h17" stroke="{color}" stroke-width="2"/>',
                f'<text x="{legend_x+22}" y="{legend_y+4}" font-size="12">{escape(label)}</text>',
            ]
    return ("\n".join(parts + ['</g></svg>']) + "\n").encode("utf-8")


def plots(splits: tuple, evaluations: dict) -> dict:
    all_energy = np.concatenate([data.values["energy"] for data in splits])
    lo, hi = float(all_energy.min()), float(all_energy.max())
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    edges = np.linspace(lo, hi, 26)
    centers = (edges[1:] + edges[:-1]) / 2

    def distribution(include_subgroups):
        panels = {}
        maximum = 0.0
        for data in splits:
            id_mask, ood_mask = detection_masks(data)
            masks = {group: data.groups == group for group in GROUPS[1:]} if include_subgroups else {
                "ID": id_mask, "OOD yemek": ood_mask,
            }
            series = []
            for label, mask in masks.items():
                count, _ = np.histogram(data.values["energy"][mask], bins=edges)
                proportions = count / mask.sum()
                maximum = max(maximum, float(proportions.max()))
                series.append((label, centers, proportions))
            panels[data.split] = series
        return two_panel_svg("MobileNet ham enerji dağılımı", "LogSumExp enerji", "Grup içi örnek oranı",
                             panels, (lo, hi), (0, maximum * 1.06))

    roc_panels, threshold_panels, coverage_panels = {}, {}, {}
    for data in splits:
        analyses = evaluations[data.split]
        roc_panels[data.split] = [
            (name, analyses[name]["separability"]["roc"]["fpr"], analyses[name]["separability"]["roc"]["tpr"])
            for name in SCORES
        ]
        id_mask, ood_mask = detection_masks(data)
        energy = data.values["energy"]
        thresholds, tp, fp = ranked_counts(energy[id_mask], energy[ood_mask])
        threshold_panels[data.split] = [
            ("ID kabulü", thresholds[::-1], (tp / id_mask.sum())[::-1]),
            ("OOD reddi", thresholds[::-1], (1 - fp / ood_mask.sum())[::-1]),
        ]
        curves = []
        for name in SCORES:
            scores = orient(name, data.values[name][id_mask])
            order = np.argsort(-scores, kind="stable")
            sorted_scores = scores[order]
            ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
            count = ends + 1
            curves.append((name, count / len(order), np.cumsum(data.correct[id_mask][order])[ends] / count))
        coverage_panels[data.split] = curves
    return {
        "energy_id_ood.svg": distribution(False),
        "energy_ood_subgroups.svg": distribution(True),
        "roc.svg": two_panel_svg("ID–OOD ROC eğrileri", "OOD yanlış kabul oranı", "ID kabul oranı",
                                 roc_panels, (0, 1), (0, 1)),
        "energy_threshold_tradeoff.svg": two_panel_svg(
            "Enerji eşiğine göre kabul ve ret", "Ham enerji eşiği", "Oran", threshold_panels, (lo, hi), (0, 1)),
        "id_coverage_accuracy.svg": two_panel_svg(
            "ID kapsama ve kabul edilen tahminlerin doğruluğu", "ID kabul oranı", "Kabul edilen ID doğruluğu",
            coverage_panels, (0, 1), (0, 1)),
    }


def fmt(value: dict) -> str:
    share = f"%{100 * value['rate']:.2f}" if value["rate"] is not None else "tanımsız"
    return f"{value['count']}/{value['total']} ({share})"


def report_markdown(result: dict) -> str:
    lines = [
        "# 4C.3 MobileNet enerji ve OOD eşik analizi", "",
        f"- MobileNet önbellek parmak izi {result['cache_fingerprint']}",
        f"- Sabit 4C.1 sıcaklığı {result['temperature']:.10f}",
        f"- Dondurulmuş eşik manifesti SHA-256 {result['frozen_sha256']}", "",
        "Ham ve kalibre MSP ile ham LogSumExp için yüksek değer ID yönündedir. "
        "Ham softmax entropisinde düşük değer ID yönündedir. Enerji, kayıtlı ham logit "
        "LogSumExp değeridir. Temperature Scaling yalnızca kalibre MSP'yi üretir.",
        "",
        "Ana metrikler ve eşik seçimi ID ile near/far OOD yemeklerini karşılaştırır. Non-Food ayrı değerlendirilir. "
        "AUROC bağları aynı noktada işler. AUPR, her tam skor grubundaki recall artışını precision ile "
        "ağırlıklandıran basamak alanıdır (AP). FPR95, en az %95 ID kabulündeki ilk ulaşılabilir noktada "
        "yanlış OOD kabul oranıdır. dev_val FPR95 yalnızca betimleyici eğri ölçüsüdür. "
        "Sabit id95 işletim noktasında dev_cal eşiği doğrudan uygulanır.",
        "",
        "Eşik taraması gözlenen ID ve OOD skorlarında yapılır. Eşit skorlar birlikte hareket eder ve "
        "sınırdaki örnek kabul edilir. Kapsama hedeflerinde hedefi sağlayan en sıkı eşik seçilir. "
        "Balanced Accuracy bağında önce daha yüksek ID kapsaması, sonra daha sıkı eşik tercih edilir.",
        "",
        "| Bölüm | Skor | AUROC | AUPR-ID | AUPR-OOD | FPR95 | FPR95'te ID kabulü |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for split, scores in result["splits"].items():
        for name, report in scores.items():
            m = report["separability"]
            lines.append(f"| {split} | {name} | {m['auroc']:.4f} | {m['aupr_id']:.4f} | {m['aupr_ood']:.4f} | "
                         f"{fmt(m['fpr95'])} | {fmt(m['fpr95_id_acceptance'])} |")
    for split, scores in result["splits"].items():
        lines += [
            "", f"## {split} üzerinde sabit eşikler", "",
            "| Skor/nokta | Eşik | ID kabul | ID ret | OOD kabul | OOD ret | Near ret | Far ret | "
            "Non-Food kabul | Non-Food ret | Kabul edilen ID doğruluğu | BA |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, entry in scores.items():
            for point, item in entry["frozen_points"].items():
                g = item["groups"]
                cells = [g["ID"]["accept"], g["ID"]["reject"], g["OOD"]["accept"], g["OOD"]["reject"],
                         g["near_ood"]["reject"], g["far_ood"]["reject"], g["NON_FOOD"]["accept"],
                         g["NON_FOOD"]["reject"], g["ID"]["classification_accuracy_accepted"]]
                lines.append(f"| {name}/{point} | {item['threshold']:.8f} | "
                             + " | ".join(map(fmt, cells)) + f" | {item['balanced_accuracy']:.4f} |")
    lines += [
        "", "## 4D için karşılaştırma adayları", "",
        "- Eşik kapalı (None), mevcut S9a davranışı için referans.",
        f"- id95 ({result['thresholds']['energy']['id95']:.8f}), ID kapsamını önceleyen başlangıç adayı.",
        f"- id90 ({result['thresholds']['energy']['id90']:.8f}), daha fazla OOD reddi için ara işletim noktası.",
        f"- balanced ({result['thresholds']['energy']['balanced']:.8f}), ID/OOD ağırlığı eşit karşılaştırma noktası.",
        "",
        "S9b yalnızca Ollama yemek adı ürettiğinde ve mevcut 25 sınıf sözlüğü adı eşleyemediğinde, "
        "yuvarlanmış backend enerji değeri eşikten kesin olarak küçükse Ollama adını kabul eder. "
        "Bu çalışma o adın doğruluğunu veya hibrit politikanın performansını ölçmez. Backend dört ondalığa "
        "yuvarlar. Aynı ham eşikler için yuvarlama duyarlılığı JSON'da ayrı gösterilir.",
        "",
        "dev_val geliştirme doğrulama kümesidir. OOD geliştirme verileri üzerinde daha önce keşifsel "
        "analiz yapıldı. Adaylar bu nedenle bağımsız nihai test kanıtı olarak yorumlanamaz.", "",
    ]
    return "\n".join(lines)


def main() -> int:
    try:
        cache = checked_path(OUTPUTS_DIR.parent, "outputs/hybrid_calibration_cache")
        source = checked_path(OUTPUTS_DIR.parent, "outputs/mobilenet_temperature_scaling/results.json")
        output = checked_path(OUTPUTS_DIR.parent, "outputs/mobilenet_energy_ood")
        confidence_bytes = source.read_bytes()
        confidence = json.loads(confidence_bytes)
        temperature = confidence["temperature"]
        if (confidence["fit_split"] != "dev_cal" or confidence["included_kind"] != "ID"
                or confidence["splits"]["dev_cal"]["before"]["count"] != 572
                or not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("4C.1 sıcaklık kaynağı veya kapsamı geçersiz.")
        indices = load_indices()
        cal, fingerprint = load_scores(cache, "dev_cal", indices["dev_cal"], temperature)
        if confidence["source"]["config_fingerprint"] != fingerprint:
            raise ValueError("Sıcaklık ve MobileNet skor önbelleği farklı yapılandırmalara ait.")
        if tuple(int((cal.groups == g).sum()) for g in GROUPS) != (572, 90, 210, 120):
            raise ValueError("dev_cal ID/near/far/Non-Food kapsamı hatalı.")
        thresholds = choose_thresholds(cal)
        frozen = {
            "fit_split": "dev_cal", "cache_fingerprint": fingerprint, "temperature": temperature,
            "temperature_source_sha256": bytes_sha256(confidence_bytes), "thresholds": thresholds,
            "bounds": {"entropy": "<=", "raw_msp": ">=", "calibrated_msp": ">=", "energy": ">="},
            "selection": "observed_score_groups; max_BA_tie_higher_ID_coverage_then_stricter",
            "source_sha256": bytes_sha256(Path(__file__).read_bytes()),
        }
        frozen_sha = bytes_sha256(canonical_json(frozen))
        frozen_file = checked_path(output, "frozen_thresholds.json")
        manifest = canonical_json({"sha256": frozen_sha, "selection": frozen})
        if frozen_file.exists():
            if frozen_file.read_bytes() != manifest:
                raise ValueError("Dondurulmuş eşik manifesti mevcut seçimle uyuşmuyor.")
        else:
            atomic_write(frozen_file, manifest)
        # Validation scores are opened only after the thresholds have been frozen.
        val, val_fingerprint = load_scores(cache, "dev_val", indices["dev_val"], temperature)
        if fingerprint != val_fingerprint or tuple(int((val.groups == g).sum()) for g in GROUPS) != (573, 90, 210, 120):
            raise ValueError("dev_val kapsamı veya MobileNet parmak izi uyuşmuyor.")
        evaluations = {data.split: evaluate(data, thresholds) for data in (cal, val)}
        result = {**frozen, "frozen_sha256": frozen_sha, "splits": evaluations}
        artifacts = {
            "results.json": (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode(),
            "report.md": report_markdown(result).encode(),
            **plots((cal, val), evaluations),
        }
        for name, content in artifacts.items():
            atomic_write(checked_path(output, name), content)
        print(f"4C.3: {frozen_sha} | {output}")
        return 0
    except (AssertionError, ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
        print(f"Enerji analizi başarısız: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
