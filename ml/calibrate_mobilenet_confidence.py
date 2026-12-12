"""Fit one MobileNet temperature from cached development ID logits."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

import numpy as np

from collect_hybrid_calibration import (
    EXPECTED_25_CLASSES, OUTPUTS_DIR, Sample, atomic_write, bytes_sha256,
    canonical_json, checked_path, is_valid_sha256_hex, load_indices, valid_result,
)

BIN_COUNT = 15
SPLITS = ("dev_cal", "dev_val")
CLASS_INDEX = {label: index for index, label in enumerate(EXPECTED_25_CLASSES)}
METRICS = {
    "top1_accuracy": "Top-1 Accuracy",
    "top3_accuracy": "Top-3 Accuracy",
    "macro_f1": "Macro F1",
    "nll": "NLL",
    "brier": "Multiclass Brier Score",
    "ece": "ECE (15 aralık)",
    "mean_confidence": "Ortalama güven",
    "accuracy_minus_confidence": "Doğruluk − güven",
}


@dataclass(frozen=True)
class IDLogits:
    split: str
    values: np.ndarray
    labels: np.ndarray


def load_id_logits(
    cache_root: Path, split: str, samples: list[Sample],
) -> tuple[IDLogits, str, dict]:
    if split not in SPLITS or any(sample.split != split for sample in samples):
        raise ValueError("Her yükleme yalnızca kendi geliştirme bölümünü içermeli.")
    directory = checked_path(cache_root, f"{split}/mobilenet")
    fingerprints = [path.name for path in directory.iterdir() if path.is_dir()]
    if len(fingerprints) != 1 or not is_valid_sha256_hex(fingerprints[0]):
        raise ValueError(f"{split}: tam bir MobileNet önbellek parmak izi bekleniyor.")
    fingerprint = fingerprints[0]
    config_dir = checked_path(directory, fingerprint)
    values, labels, seen = [], [], set()
    config = None
    for sample in sorted(samples, key=lambda item: item.record_id):
        if sample.kind != "ID":
            continue
        record_id = sample.record_id
        stem = bytes_sha256(record_id.encode("utf-8"))
        path = checked_path(config_dir, f"{stem}.json")
        try:
            if record_id in seen:
                raise ValueError("Yinelenen ID kaydı.")
            envelope = json.loads(path.read_bytes())
            body = envelope["record"]
            identity = body["identity"]
            record_config = identity["config"]
            expected_identity = {
                "split": split, "record_id": record_id, "kind": "ID",
                "expected_label": sample.label, "index_sha256": sample.image_sha256,
                "rgb_or_ood_sha256": sample.rgb_sha256, "engine": "mobilenet",
                "config_fingerprint": fingerprint, "config": record_config,
                "image_sha256": identity["image_sha256"],
            }
            if (
                envelope["sha256"] != bytes_sha256(canonical_json(body))
                or identity != expected_identity
                or not is_valid_sha256_hex(identity["image_sha256"])
                or not is_valid_sha256_hex(body["processed_sha256"])
                or bytes_sha256(canonical_json(record_config)) != fingerprint
                or record_config["model_id"] != "mobilenetv3_small_25class"
                or not is_valid_sha256_hex(record_config["checkpoint_sha256"])
                or not valid_result("mobilenet", body["result"])
            ):
                raise ValueError("Önbellek kimliği, bütünlük özeti veya model çıktısı geçersiz.")
            if config is not None and record_config != config:
                raise ValueError("Model yapılandırması tutarsız.")
            config = record_config
            logits = body["result"]["logits"]
            values.append([logits[label] for label in EXPECTED_25_CLASSES])
            labels.append(CLASS_INDEX[sample.label])
            seen.add(record_id)
        except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
            raise ValueError(f"{split}/{record_id}: {exc}") from exc
    if config is None:
        raise ValueError(f"{split}: geçerli ID kaydı yok.")
    return IDLogits(split, np.array(values, dtype=np.float64), np.array(labels)), fingerprint, config


def centered_logits(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or not logits.shape[0] or logits.shape[1] < 3 or not np.isfinite(logits).all():
        raise ValueError("Sonlu, en az üç sınıflı logit matrisi gerekiyor.")
    with np.errstate(over="ignore"):
        centered = logits - logits.max(axis=1, keepdims=True)
    if not np.isfinite(centered).all():
        raise ValueError("Logit farkları float64 aralığını aşıyor.")
    return centered


def log_softmax(centered: np.ndarray, temperature: float) -> np.ndarray:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Sıcaklık pozitif ve sonlu olmalı.")
    with np.errstate(over="ignore", under="ignore"):
        scaled = centered / temperature
        result = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
    if not np.isfinite(result).all():
        raise ValueError("Ölçeklenmiş log olasılıklar float64 aralığını aşıyor.")
    return result


def targets_for(data: IDLogits, logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(data.labels)
    if labels.shape != (len(logits),) or labels.dtype.kind not in "iu" or np.any(
        (labels < 0) | (labels >= logits.shape[1])
    ):
        raise ValueError("Gerçek sınıf indeksleri geçersiz.")
    return np.arange(len(labels)), labels


def fit_temperature(data: IDLogits) -> float:
    if data.split != "dev_cal":
        raise ValueError("Sıcaklık yalnızca dev_cal üzerinde öğrenilebilir.")
    centered = centered_logits(data.values)
    rows, labels = targets_for(data, centered)
    true_logits = centered[rows, labels]

    def nll_derivative(inverse_temperature: float) -> float:
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(centered * inverse_temperature)
        probs = weights / weights.sum(axis=1, keepdims=True)
        return float(np.mean((probs * centered).sum(axis=1) - true_logits))

    # NLL is convex in inverse temperature. Locate its stationary point by bisection.
    if np.all(centered == 0):
        return 1.0
    if nll_derivative(0) >= 0 or np.all(true_logits == 0):
        raise ValueError("Bu veri için sonlu ve pozitif bir NLL minimumu bulunmuyor.")
    low, high = 0.0, 1.0
    for _ in range(100):
        if nll_derivative(high) >= 0:
            break
        high *= 2
    else:
        raise ValueError("NLL minimumu sayısal olarak sınırlandırılamadı.")
    for _ in range(100):
        middle = (low + high) / 2
        if nll_derivative(middle) < 0:
            low = middle
        else:
            high = middle
        if math.isclose(low, high, rel_tol=1e-13):
            break
    temperature = 2 / (low + high)
    log_softmax(centered, temperature)
    return temperature


def evaluate(data: IDLogits, temperature: float) -> tuple[dict, np.ndarray]:
    centered = centered_logits(data.values)
    rows, labels = targets_for(data, centered)
    log_probs = log_softmax(centered, temperature)
    probs = np.exp(log_probs)
    # Rank scaled logits to avoid probability underflow creating artificial ties.
    ranking = np.argsort(-(centered / temperature), axis=1, kind="stable")
    predicted = ranking[:, 0]
    correct = predicted == labels
    confidence = probs[rows, predicted]
    accuracy = float(correct.mean())
    mean_confidence = float(confidence.mean())
    classes = centered.shape[1]
    true_counts = np.bincount(labels, minlength=classes)
    predicted_counts = np.bincount(predicted, minlength=classes)
    true_positives = np.bincount(labels[correct], minlength=classes)
    support = true_counts + predicted_counts
    f1 = np.divide(2 * true_positives, support, out=np.zeros(classes), where=support != 0)
    residuals = probs.copy()
    residuals[rows, labels] -= 1

    edges = np.linspace(0, 1, BIN_COUNT + 1)
    membership = np.searchsorted(edges[1:-1], confidence, side="right")
    bins, ece = [], 0.0
    for index in range(BIN_COUNT):
        selected = membership == index
        count = int(selected.sum())
        bin_confidence = float(confidence[selected].mean()) if count else None
        bin_accuracy = float(correct[selected].mean()) if count else None
        if count:
            ece += count / len(rows) * abs(bin_confidence - bin_accuracy)
        bins.append({
            "lower": float(edges[index]), "upper": float(edges[index + 1]), "count": count,
            "mean_confidence": bin_confidence, "accuracy": bin_accuracy,
        })
    return {
        "count": len(rows),
        "metrics": {
            "top1_accuracy": accuracy,
            "top3_accuracy": float(np.any(ranking[:, :3] == labels[:, None], axis=1).mean()),
            "macro_f1": float(f1.mean()),
            "nll": float(-log_probs[rows, labels].mean()),
            "brier": float(np.square(residuals).sum(axis=1).mean()),
            "ece": ece,
            "mean_confidence": mean_confidence,
            "accuracy_minus_confidence": accuracy - mean_confidence,
        },
        "bins": bins,
    }, ranking


def compare(cal: IDLogits, val: IDLogits) -> dict:
    if (cal.split, val.split) != SPLITS:
        raise ValueError("Kalibrasyon ve doğrulama bölümleri ayrı ve doğru sırada olmalı.")
    temperature = fit_temperature(cal)
    result = {"temperature": temperature, "splits": {}}
    for data in (cal, val):
        before, baseline_ranking = evaluate(data, 1.0)
        after, scaled_ranking = evaluate(data, temperature)
        original_ranking = np.argsort(-data.values, axis=1, kind="stable")
        same_ranking = (
            np.array_equal(original_ranking, baseline_ranking)
            and np.array_equal(original_ranking, scaled_ranking)
        )
        if not same_ranking:
            raise ValueError(f"{data.split}: sınıf sıralaması değişti.")
        result["splits"][data.split] = {
            "before": before, "after": after, "class_ranking_preserved": same_ranking,
            "delta_after_minus_before": {
                key: after["metrics"][key] - before["metrics"][key] for key in METRICS
            },
        }
    return result


def reliability_svg(split: str, comparison: dict) -> bytes:
    left, top, size = 80, 75, 400
    right, bottom = left + size, top + size
    count = comparison["before"]["count"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="560" height="565" viewBox="0 0 560 565" '
        'role="img" aria-labelledby="title description">',
        f'<title id="title">MobileNet güven diyagramı · {split}</title>',
        '<desc id="description">Kalibrasyon öncesi ve sonrası, dolu güven aralıklarında '
        'ortalama güven ve gözlenen doğruluk.</desc>',
        '<rect width="560" height="565" fill="#fff"/>',
        '<g font-family="Arial, sans-serif" fill="#17243a">',
        f'<text x="80" y="29" font-size="21" font-weight="bold">{split} · MobileNet güven diyagramı</text>',
        f'<text x="80" y="52" font-size="13">{count} ID görseli · 15 eşit genişlikte aralık</text>',
    ]
    for step in range(6):
        value = step / 5
        x, y = left + size * value, bottom - size * value
        parts.extend([
            f'<path d="M{x},{top} V{bottom} M{left},{y} H{right}" stroke="#dbe3ec"/>',
            f'<text x="{x}" y="{bottom + 20}" text-anchor="middle" font-size="12">{value:.1f}</text>',
            f'<text x="{left - 9}" y="{y + 4}" text-anchor="end" font-size="12">{value:.1f}</text>',
        ])
    parts.extend([
        f'<path d="M{left},{top} V{bottom} H{right}" fill="none" stroke="#415267"/>',
        f'<path d="M{left},{bottom} L{right},{top}" stroke="#718096" stroke-dasharray="5 5"/>',
        '<text x="280" y="521" text-anchor="middle" font-size="14">Ortalama tahmin güveni</text>',
        '<text x="27" y="275" text-anchor="middle" font-size="14" '
        'transform="rotate(-90 27 275)">Gözlenen doğruluk</text>',
    ])
    for phase, color, legend_x, label in (
        ("before", "#5b36a8", 84, "Önce"),
        ("after", "#087e81", 200, "Sonra"),
    ):
        for item in comparison[phase]["bins"]:
            if item["count"] == 0:
                continue
            x = left + size * item["mean_confidence"]
            y = bottom - size * item["accuracy"]
            title = f'{label} · n={item["count"]} · güven={item["mean_confidence"]:.4f} · doğruluk={item["accuracy"]:.4f}'
            if phase == "before":
                parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="5" fill="#fff" '
                             f'stroke="{color}" stroke-width="2"><title>{title}</title></circle>')
            else:
                parts.append(f'<rect x="{x-3:.3f}" y="{y-3:.3f}" width="6" height="6" '
                             f'fill="{color}"><title>{title}</title></rect>')
        ece = comparison[phase]["metrics"]["ece"]
        if phase == "before":
            parts.append(f'<circle cx="{legend_x}" cy="544" r="5" fill="#fff" stroke="{color}" stroke-width="2"/>')
        else:
            parts.append(f'<rect x="{legend_x-3}" y="541" width="6" height="6" fill="{color}"/>')
        parts.append(f'<text x="{legend_x+12}" y="548" font-size="12">{label} · ECE {ece:.4f}</text>')
    parts.extend([
        '<path d="M330,544 h22" stroke="#718096" stroke-dasharray="5 5"/>',
        '<text x="358" y="548" font-size="12">İdeal uyum</text>',
        '</g></svg>',
    ])
    return "\n".join(parts).encode("utf-8")


def markdown_report(result: dict) -> str:
    source = result["source"]
    rows = [
        "# 4C.1 MobileNet güven kalibrasyonu", "",
        f"- Öğrenilen sıcaklık **{result['temperature']:.10f}**",
        f"- Model `{source['model_id']}`",
        f"- Kaynak önbellek parmak izi `{source['config_fingerprint']}`",
        f"- Checkpoint SHA-256 `{source['checkpoint_sha256']}`",
        "- Uyumlama için yalnızca 572 `dev_cal` ID kaydındaki 25 sınıflı ham logit ve gerçek etiket kullanıldı.",
        "- Aynı sıcaklık 573 `dev_val` ID kaydına sabit uygulandı. `dev_val` geliştirme doğrulama kümesidir.",
        "",
        "NLL doğal logaritma kullanır. Brier skoru, sınıflar üzerindeki karesel hataların "
        "toplamının görsel başına ortalamasıdır. Macro F1 tüm sınıfları eşit ağırlıklandırır. "
        "ECE 15 eşit genişlikte aralığı örnek sayısıyla ağırlıklandırır. Sol sınırlar dahildir "
        "ve son aralık 1 değerini içerir. Doğruluk − güven işaretli bir farktır.",
        "",
        "| Metrik | dev_cal önce | dev_cal sonra | dev_val önce | dev_val sonra |",
        "|---|---:|---:|---:|---:|",
    ]
    for metric, label in METRICS.items():
        cells = [f"{result['splits'][split][phase]['metrics'][metric]:.6f}"
                 for split in SPLITS for phase in ("before", "after")]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    rows += ["", "Her iki bölümde bütün sınıfların sırası, Top-1, Top-3 ve Macro F1 korundu.", "",
             "Geliştirme doğrulaması üzerindeki değişimler (sonra − önce).", ""]
    for key in ("nll", "brier", "ece"):
        delta = result["splits"]["dev_val"]["delta_after_minus_before"][key]
        direction = "iyileşti" if delta < 0 else "kötüleşti" if delta > 0 else "eşit kaldı"
        rows.append(f"- {METRICS[key]} {direction} (`{delta:+.6f}`).")
    rows += ["", "OOD ve Non-Food görselleri optimizasyona veya bu metriklere dahil edilmedi. "
             "Bu gruplarda kalibre edilmiş softmax skorları doğruluğu garanti etmez. "
             "Sonuçların kapsamı ID geliştirme bölümleridir.", "",
             "[dev_cal güven diyagramı](reliability_dev_cal.svg) · "
             "[dev_val güven diyagramı](reliability_dev_val.svg) · "
             "[Aralık verileri ve sayısal sonuçlar](results.json)", ""]
    return "\n".join(rows)


def main() -> int:
    cache = checked_path(OUTPUTS_DIR.parent, "outputs/hybrid_calibration_cache")
    output = checked_path(OUTPUTS_DIR.parent, "outputs/mobilenet_temperature_scaling")
    try:
        indices = load_indices()
        cal, fingerprint, config = load_id_logits(cache, "dev_cal", indices["dev_cal"])
        val, val_fingerprint, val_config = load_id_logits(cache, "dev_val", indices["dev_val"])
        if (len(cal.labels), len(val.labels)) != (572, 573):
            raise ValueError("Beklenen ID kapsamı 572 dev_cal ve 573 dev_val kaydıdır.")
        if fingerprint != val_fingerprint or config != val_config:
            raise ValueError("Geliştirme bölümlerindeki MobileNet model yapılandırmaları farklı.")
        result = compare(cal, val)
        result.update({
            "method": "temperature_scaling_nll",
            "source": {"config_fingerprint": fingerprint, **config},
            "fit_split": "dev_cal",
            "evaluation_split": "dev_val",
            "included_kind": "ID",
            "development_validation_only": True,
            "class_order": EXPECTED_25_CLASSES,
            "ece_bins": BIN_COUNT,
            "numpy_version": np.__version__,
        })
        artifacts = {
            "results.json": (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"),
            "report.md": markdown_report(result).encode("utf-8"),
            **{f"reliability_{split}.svg": reliability_svg(split, result["splits"][split]) for split in SPLITS},
        }
        for name, data in artifacts.items():
            atomic_write(checked_path(output, name), data)
    except (AssertionError, OSError, ValueError) as exc:
        print(f"Kalibrasyon başarısız: {exc}", file=sys.stderr)
        return 1
    print(f"Sıcaklık: {result['temperature']:.10f}\nÇıktılar: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
