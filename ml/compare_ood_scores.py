#!/usr/bin/env python3
"""
NutriAI — OOD Skor Yöntemleri Karşılaştırma ve Analiz Scripti
==============================================================
Bu script, dört sınıflı MobileNetV3-Small temel modelimiz üzerinde bilinmeyen
yemek tespiti (Out-of-Distribution / OOD Detection) için dört farklı belirsizlik
ve güven skorunu karşılaştırır:

  1. Maximum Softmax Probability (MSP):
     - Formül: MSP(x) = max_i p_i (burada p = softmax(logits))
     - Yön: Yüksek değer -> ID (modelin en olası sınıfa atadığı tepe olasılık)
     - AUROC skoru: S_MSP = max_i p_i

  2. Softmax Entropisi (Softmax Entropy):
     - Formül: H(p) = - sum_{i=1}^C p_i * ln(p_i)
     - Yön: Düşük değer -> ID (belirsizlik azaldıkça entropi sıfıra yaklaşır)
     - AUROC skoru (Yüksek = ID): S_Entropy = -H(p) (negatif entropi)

  3. Top-1 / Top-2 Olasılık Farkı (Probability Margin):
     - Formül: Margin(x) = p_(1) - p_(2) (en yüksek iki olasılık farkı)
     - Yön: Yüksek değer -> ID (kararsızlık azaldıkça fark bire yaklaşır)
     - AUROC skoru: S_Margin = p_(1) - p_(2)

  4. Enerji Skoru (Energy Score, T=1):
     - Serbest Enerji Formülü: E(x; T) = -T * ln sum_{i=1}^C exp(z_i / T)
     - T=1 için: E(x) = -ln sum_{i=1}^C exp(z_i) = -LogSumExp(z)
     - Yön: Fiziksel modellerde yüksek veri yoğunluğu (ID) düşük serbest enerjiye
       karşılık gelir. OOD dedektörü olarak yüksek değerin ID'yi göstermesi için
       negatif serbest enerji kullanılır:
       S_Energy = -E(x) = LogSumExp(z) = ln sum_{i=1}^C exp(z_i)
     - AUROC skoru: S_Energy = LogSumExp(z)

Önemli Metodolojik Sınırlar ve Uyarılar:
  - Bu analiz keşif amaçlıdır (exploratory).
  - Aynı geliştirme/doğrulama kümesi üzerinde en iyi skoru seçip nihai başarı
    ilan etmek aşırı iyimser (optimistic bias / data snooping) sonuçlar doğurabilir.
  - Hiçbir güven veya karar eşiği otomatik olarak seçilmez veya uygulanmaz.
  - Hugging Face veri setinin yalnızca 'eval' bölümü kullanılır; 'test' bölümüne
    kesinlikle dokunulmaz.
"""

from collections import defaultdict
import csv
import io
import json
import math
import os
from pathlib import Path
import sys

from datasets import Image as DatasetImage, load_dataset
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import torchvision.transforms as transforms

# ── Yapılandırma ve Sabitler ──────────────────────────────────────────────────

DATASET_NAME = "yunusserhat/TurkishFoods-15"
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "hf_cache"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "mobilenetv3_small_baseline.pt"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

ID_EVAL_CSV = DATA_DIR / "clean_eval.csv"
OOD_EVAL_CSV = DATA_DIR / "ood_eval.csv"
COMPARISON_CSV = OUTPUT_DIR / "ood_score_comparison.csv"
COMPARISON_JSON = OUTPUT_DIR / "ood_score_comparison.json"

BATCH_SIZE = 32
IMAGE_SIZE = 224
CROP_SIZE = 256

LINE = "─" * 68
DOUBLE_LINE = "═" * 68


# ── Görsel Okuma Fonksiyonu ───────────────────────────────────────────────────


def _safe_load_pil(example: dict) -> Image.Image:
    """Hugging Face örneğindeki görseli (bytes, path veya Pillow) RGB olarak açar."""
    raw = example.get("image")
    if raw is None:
        raise ValueError("Örnekte 'image' alanı bulunamadı.")

    if isinstance(raw, Image.Image):
        return raw.convert("RGB")

    if isinstance(raw, dict):
        img_bytes = raw.get("bytes")
        if img_bytes:
            with Image.open(io.BytesIO(img_bytes)) as src_img:
                return src_img.convert("RGB")

        img_path = raw.get("path")
        if img_path and os.path.isfile(img_path):
            with Image.open(img_path) as src_img:
                return src_img.convert("RGB")

    raise ValueError(f"Desteklenmeyen veya okunamayan görsel formatı: {type(raw)}")


def _resolve_label(example: dict, label_names: list[str] | None) -> str:
    """Veri setindeki bir örnekten kategori adını çıkarır."""
    label = example.get("label")
    if label_names is not None and isinstance(label, int):
        return label_names[label]
    return str(label)


# ── Veri Kümesi Sınıfı ────────────────────────────────────────────────────────


class ScoreComparisonDataset(Dataset):
    """Bellek kontrollü PyTorch Dataset sınıfı."""

    def __init__(self, hf_dataset, records: list[dict], transform=None):
        self.hf_dataset = hf_dataset
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        orig_idx = rec["original_index"]
        example = self.hf_dataset[orig_idx]
        pil_img = _safe_load_pil(example)

        try:
            if self.transform is not None:
                tensor_img = self.transform(pil_img)
            else:
                tensor_img = pil_img
        finally:
            if hasattr(pil_img, "close") and callable(pil_img.close):
                pil_img.close()

        return tensor_img, idx


# ── Model Yükleme (Ağırlıkları Tekrar İndirmeden) ─────────────────────────────


def load_trained_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, list[str], dict]:
    """
    Yerel checkpoint dosyasından MobileNetV3-Small modelini yükler.
    weights=None ile internetten model ağırlığı indirilmesi kesinlikle engellenir.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"❌ Model dosyası bulunamadı:\n  -> {checkpoint_path}\n"
            f"Lütfen önce 'ml/train_baseline.py' scriptini çalıştırarak modeli eğitin."
        )

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    except Exception as exc:
        raise RuntimeError(f"❌ Model checkpoint okunamadı: {exc}")

    class_names = checkpoint.get("class_names")
    if not class_names or not isinstance(class_names, list):
        raise ValueError("❌ Checkpoint içinde 'class_names' alanı bulunamadı!")

    num_classes = len(class_names)

    try:
        model = models.mobilenet_v3_small(weights=None)
    except (AttributeError, TypeError):
        model = models.mobilenet_v3_small(pretrained=False)

    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)

    state_dict = checkpoint.get("model_state_dict")
    if state_dict is None:
        raise ValueError("❌ Checkpoint içinde 'model_state_dict' anahtarı bulunamadı!")

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, class_names, checkpoint


# ── CSV Doğrulama ve Bütünlük Kontrolleri ─────────────────────────────────────


def load_and_validate_csv(csv_path: Path, split_type: str) -> list[dict]:
    """CSV dosyasını doğrular ve geçerli kayıtları okur."""
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"❌ HATA: '{split_type}' için beklenen CSV dosyası bulunamadı:\n  -> {csv_path}"
        )

    records = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"original_index", "label", "sha256"}
        fieldnames = set(reader.fieldnames or [])

        if not required_cols.issubset(fieldnames):
            raise ValueError(
                f"❌ HATA: {csv_path.name} dosyasında gerekli sütunlar eksik: {required_cols - fieldnames}"
            )

        for row_num, row in enumerate(reader, start=2):
            idx_str = (row.get("original_index") or "").strip()
            label = (row.get("label") or "").strip()
            sha = (row.get("sha256") or "").strip()

            if not idx_str or not label or not sha:
                raise ValueError(
                    f"❌ HATA: {csv_path.name} satır {row_num}: Eksik alan tespit edildi: {row}"
                )

            try:
                orig_idx = int(idx_str)
            except ValueError:
                raise ValueError(
                    f"❌ HATA: {csv_path.name} satır {row_num}: 'original_index' sayısal olmalıdır: '{idx_str}'"
                )

            records.append({
                "original_index": orig_idx,
                "label": label,
                "sha256": sha,
                "split_type": split_type,
            })

    if not records:
        raise ValueError(f"❌ HATA: {csv_path.name} dosyası boş!")

    return records


def verify_no_overlap(id_records: list[dict], ood_records: list[dict]) -> None:
    """ID ve OOD listeleri arasında ortak görsel (SHA-256) veya indeks olmadığını denetler."""
    id_hashes = {r["sha256"] for r in id_records}
    ood_hashes = {r["sha256"] for r in ood_records}
    common_hashes = id_hashes & ood_hashes

    if common_hashes:
        raise ValueError(
            f"❌ KRİTİK VERİ ÇAKIŞMASI: ID ve OOD listeleri arasında {len(common_hashes)} "
            f"adet ortak SHA-256 hash'i tespit edildi!"
        )

    id_indices = {r["original_index"] for r in id_records}
    ood_indices = {r["original_index"] for r in ood_records}
    common_indices = id_indices & ood_indices

    if common_indices:
        raise ValueError(
            f"❌ KRİTİK VERİ ÇAKIŞMASI: ID ve OOD listelerinde aynı 'original_index' değerine sahip "
            f"{len(common_indices)} adet örnek tespit edildi: {sorted(list(common_indices))[:10]}!"
        )


def verify_indices(records: list[dict], dataset_len: int, split_name: str) -> None:
    """İndekslerin ilgili Hugging Face bölümü sınırları içinde olduğunu kontrol eder."""
    out_of_bounds = [
        r["original_index"]
        for r in records
        if r["original_index"] < 0 or r["original_index"] >= dataset_len
    ]
    if out_of_bounds:
        raise IndexError(
            f"❌ HATA: {split_name} listesinde {len(out_of_bounds)} adet sınır dışı indeks var! "
            f"(Veri seti boyutu: {dataset_len:,}, Hatalı: {out_of_bounds[:5]})"
        )


def verify_labels_with_dataset(
    records: list[dict],
    hf_dataset,
    label_names: list[str] | None,
    split_type: str,
    class_names: list[str],
) -> None:
    """
    CSV içerisindeki etiketlerin Hugging Face 'eval' bölümündeki gerçek etiketlerle
    birebir eşleştiğini ve sınıf kısıtlarına uyduğunu doğrular.
    """
    known_set = set(class_names)

    for rec in records:
        orig_idx = rec["original_index"]
        csv_label = rec["label"]

        example = hf_dataset[orig_idx]
        actual_label = _resolve_label(example, label_names)

        if csv_label != actual_label:
            raise ValueError(
                f"❌ ETİKET UYUŞMAZLIĞI: '{split_type}' CSV dosyasındaki indeks {orig_idx} için "
                f"etiket '{csv_label}', ancak veri setindeki gerçek etiket '{actual_label}'!"
            )

        if split_type == "ID":
            if csv_label not in known_set:
                raise ValueError(
                    f"❌ GEÇERSİZ ID ETİKETİ: ID listesindeki '{csv_label}' etiketi (indeks {orig_idx}) "
                    f"bilinen sınıflar ({sorted(known_set)}) arasında bulunamadı!"
                )
        elif split_type == "OOD":
            if csv_label in known_set:
                raise ValueError(
                    f"❌ GEÇERSİZ OOD ETİKETİ: OOD listesindeki '{csv_label}' etiketi (indeks {orig_idx}) "
                    f"modelin bildiği 4 sınıftan birine ait! OOD listesi bilinen sınıfları içeremez."
                )


# ── İstatistik ve AUROC Hesaplama ────────────────────────────────────────────


def compute_percentile(sorted_data: list[float], p: float) -> float:
    """Sıralanmış veri listesinden yüzdelik dilim (percentile) hesaplar."""
    if not sorted_data:
        return 0.0
    n = len(sorted_data)
    if n == 1:
        return sorted_data[0]
    rank = (p / 100.0) * (n - 1)
    k = int(rank)
    d = rank - k
    if k + 1 < n:
        return sorted_data[k] + d * (sorted_data[k + 1] - sorted_data[k])
    return sorted_data[-1]


def compute_distribution_stats(scores: list[float]) -> dict:
    """Skor listesi için temel istatistikleri ve dağılım dilimlerini hesaplar."""
    if not scores:
        return {
            "count": 0, "mean": 0.0, "std": 0.0,
            "min": 0.0, "p10": 0.0, "p25": 0.0,
            "median": 0.0, "p75": 0.0, "p90": 0.0, "max": 0.0,
        }

    sorted_s = sorted(scores)
    n = len(sorted_s)
    mean_val = sum(sorted_s) / n

    variance = sum((x - mean_val) ** 2 for x in sorted_s) / n
    std_val = math.sqrt(variance)

    return {
        "count": n,
        "mean": float(mean_val),
        "std": float(std_val),
        "min": float(sorted_s[0]),
        "p10": float(compute_percentile(sorted_s, 10.0)),
        "p25": float(compute_percentile(sorted_s, 25.0)),
        "median": float(compute_percentile(sorted_s, 50.0)),
        "p75": float(compute_percentile(sorted_s, 75.0)),
        "p90": float(compute_percentile(sorted_s, 90.0)),
        "max": float(sorted_s[-1]),
    }


def compute_auroc(y_true: list[int], y_scores: list[float]) -> float:
    """
    Mann-Whitney U testi formülüyle ikili sınıflandırma AUROC değerini hesaplar.
    Eşit skorlar (ties) için ortalama sıra (midpoint rank) yöntemi uygulanır.
      y_true   : 1 (ID - Pozitif), 0 (OOD - Negatif)
      y_scores : ID-yönlü skor (yüksek skor = ID olma ihtimali yüksek)
    """
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = len(y_true) - n_pos

    if n_pos == 0 or n_neg == 0:
        return 0.0

    # Skorlara göre küçükten büyüğe sırala
    paired = sorted(zip(y_scores, y_true), key=lambda x: x[0])

    # Eşit skorlar için ortalama sıra ata
    ranks = [0.0] * len(paired)
    i = 0
    while i < len(paired):
        j = i
        while j < len(paired) and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j

    # Pozitif örneklerin rank toplamı
    rank_sum_pos = sum(ranks[idx] for idx, (_, y) in enumerate(paired) if y == 1)

    # Mann-Whitney U istatistiği
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    auroc = u_stat / (n_pos * n_neg)
    return float(auroc)


# ── Çıkarım ve Çoklu OOD Skoru Hesaplama ──────────────────────────────────────


def run_inference_and_compute_scores(
    model: nn.Module,
    records: list[dict],
    hf_dataset,
    class_names: list[str],
    device: torch.device,
) -> list[dict]:
    """
    Model üzerinden tek bir çıkarım geçişi (single inference pass) yaparak
    her görsel için 4 farklı OOD skorunu tam float hassasiyetiyle hesaplar.
    """
    eval_transform = transforms.Compose([
        transforms.Resize(CROP_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    dataset = ScoreComparisonDataset(hf_dataset=hf_dataset, records=records, transform=eval_transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    results = []

    with torch.inference_mode():
        for images, batch_indices in dataloader:
            images = images.to(device)
            logits = model(images)  # [B, num_classes]

            # 1. Softmax olasılıkları ve sıralama
            probs = torch.softmax(logits, dim=1)  # [B, 4]
            sorted_probs, sorted_indices = torch.sort(probs, dim=1, descending=True)

            # Skor 1: Maximum Softmax Probability (MSP)
            top1_probs = sorted_probs[:, 0]
            pred_indices = sorted_indices[:, 0]

            # Skor 2: Softmax Entropisi: -sum(p * ln(p))
            clamped_probs = torch.clamp(probs, min=1e-12)
            entropies = -torch.sum(probs * torch.log(clamped_probs), dim=1)

            # Skor 3: Margin (Top-1 - Top-2)
            top2_probs = sorted_probs[:, 1]
            margins = top1_probs - top2_probs

            # Skor 4: Energy Score (T=1)
            # Serbest enerji: E(x) = -LogSumExp(logits)
            # ID-yönlü Enerji Skoru: -E(x) = LogSumExp(logits)
            energy_scores = torch.logsumexp(logits, dim=1)

            for i, item_idx in enumerate(batch_indices.tolist()):
                rec = records[item_idx]
                top_class = class_names[pred_indices[i].item()]

                results.append({
                    "original_index": rec["original_index"],
                    "split": rec["split_type"],
                    "true_label": rec["label"],
                    "predicted_class": top_class,
                    "msp": float(top1_probs[i].item()),
                    "entropy": float(entropies[i].item()),
                    "margin": float(margins[i].item()),
                    "energy_score": float(energy_scores[i].item()),
                    "sha256": rec["sha256"],
                })

    return results


# ── Raporlama ve Dosya Kaydı ──────────────────────────────────────────────────


def analyze_and_export(
    id_results: list[dict],
    ood_results: list[dict],
    class_names: list[str],
    checkpoint_info: dict,
    device: torch.device,
) -> None:
    all_results = id_results + ood_results
    y_true = [1 if r["split"] == "ID" else 0 for r in all_results]

    # 1. ID Sınıflandırma Doğruluğu Denetimi
    id_correct = sum(1 for r in id_results if r["true_label"] == r["predicted_class"])
    id_total = len(id_results)
    id_accuracy = (id_correct / id_total) * 100.0 if id_total > 0 else 0.0

    per_class_stats = {}
    for c in class_names:
        c_items = [r for r in id_results if r["true_label"] == c]
        c_correct = sum(1 for r in c_items if r["predicted_class"] == c)
        c_tot = len(c_items)
        c_acc = (c_correct / c_tot) * 100.0 if c_tot > 0 else 0.0
        per_class_stats[c] = {"total": c_tot, "correct": c_correct, "accuracy_pct": round(c_acc, 2)}

    # 2. Metrik Tanımları ve AUROC Yönleri
    # AUROC hesabında pozitif sınıf = ID (y_true=1), bu nedenle skor yönü:
    # Yüksek skor -> ID'yi temsil etmelidir.
    methods_meta = [
        {
            "id": "msp",
            "name": "Maximum Softmax Probability (MSP)",
            "formula": "max_i p_i (Softmax tepe olasılığı)",
            "direction_note": "Yüksek MSP -> ID",
            "auroc_score_fn": lambda r: r["msp"],
            "raw_score_fn": lambda r: r["msp"],
        },
        {
            "id": "entropy",
            "name": "Softmax Entropisi (Entropy)",
            "formula": "H(p) = -sum(p_i * ln(p_i))",
            "direction_note": "Düşük Entropi -> ID | AUROC hesabı için -H(p) kullanıldı.",
            "auroc_score_fn": lambda r: -r["entropy"],  # Negatif entropi: Yüksek = ID
            "raw_score_fn": lambda r: r["entropy"],
        },
        {
            "id": "margin",
            "name": "Top-1 / Top-2 Margin",
            "formula": "p_(1) - p_(2) (En yüksek iki olasılık farkı)",
            "direction_note": "Yüksek Margin -> ID",
            "auroc_score_fn": lambda r: r["margin"],
            "raw_score_fn": lambda r: r["margin"],
        },
        {
            "id": "energy",
            "name": "Enerji Skoru (Energy, T=1)",
            "formula": "-E(x; T=1) = LogSumExp(logits) = ln sum(exp(z_i))",
            "direction_note": "Düşük serbest enerji E(x) -> ID | ID-yönlü dedektör için -E(x) = LogSumExp(z) kullanıldı.",
            "auroc_score_fn": lambda r: r["energy_score"],
            "raw_score_fn": lambda r: r["energy_score"],
        },
    ]

    method_reports = []
    for m in methods_meta:
        scores_for_auroc = [m["auroc_score_fn"](r) for r in all_results]
        auroc_val = compute_auroc(y_true, scores_for_auroc)

        id_raw = [m["raw_score_fn"](r) for r in id_results]
        ood_raw = [m["raw_score_fn"](r) for r in ood_results]

        id_dist = compute_distribution_stats(id_raw)
        ood_dist = compute_distribution_stats(ood_raw)

        method_reports.append({
            "id": m["id"],
            "name": m["name"],
            "formula": m["formula"],
            "direction_note": m["direction_note"],
            "auroc": float(auroc_val),
            "auroc_pct": round(auroc_val * 100.0, 2),
            "id_distribution": id_dist,
            "ood_distribution": ood_dist,
        })

    # AUROC skoruna göre azalan sırada sırala
    method_reports.sort(key=lambda x: x["auroc"], reverse=True)

    # ── Konsol Raporu ─────────────────────────────────────────────────────────

    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — OOD Skor Yöntemleri Karşılaştırma Raporu")
    print(DOUBLE_LINE)
    print(f"  Model             : MobileNetV3-Small Baseline")
    print(f"  Cihaz             : {device}")
    print(f"  Örnek Dağılımı    : {len(id_results)} Bilinen (ID) + {len(ood_results)} Bilinmeyen (OOD) = {len(all_results)} Toplam")

    print(f"\n{LINE}")
    print("  1) Bilinen Yemeklerin (ID) Sınıflandırma Doğruluğu")
    print(LINE)
    print(f"    • Genel Doğruluk (Accuracy) : %{id_accuracy:.2f} ({id_correct}/{id_total} doğru)")
    for c, c_info in per_class_stats.items():
        print(f"      - {c:<15}: %{c_info['accuracy_pct']:>6.2f} ({c_info['correct']}/{c_info['total']})")

    print(f"\n{LINE}")
    print("  2) Yöntemlerin AUROC Karşılaştırması (ID vs OOD Ayırt Etme)")
    print(LINE)
    header_fmt = "  {:<4} | {:<28} | {:<10} | {:<20} | {:<20}"
    row_fmt    = "  {:<4} | {:<28} | %{:<9.2f} | {:<20} | {:<20}"
    print(header_fmt.format("Sıra", "Yöntem", "AUROC", "ID Ort ± Std", "OOD Ort ± Std"))
    print("  " + "─" * 90)

    for rank, m in enumerate(method_reports, start=1):
        id_str = f"{m['id_distribution']['mean']:.3f} ± {m['id_distribution']['std']:.3f}"
        ood_str = f"{m['ood_distribution']['mean']:.3f} ± {m['ood_distribution']['std']:.3f}"
        print(row_fmt.format(rank, m["name"][:28], m["auroc_pct"], id_str, ood_str))

    print(f"\n{LINE}")
    print("  3) Yöntemlerin Detaylı Dağılım İstatistikleri (Min, Medyan, Maks)")
    print(LINE)
    for m in method_reports:
        print(f"  [{m['name']}]")
        print(f"    Formül     : {m['formula']}")
        print(f"    Yön / Not  : {m['direction_note']}")
        id_d = m["id_distribution"]
        ood_d = m["ood_distribution"]
        print(f"    ID Dağılım  (n={id_d['count']}) : Min={id_d['min']:.4f} | Q1={id_d['p25']:.4f} | Medyan={id_d['median']:.4f} | Q3={id_d['p75']:.4f} | Maks={id_d['max']:.4f}")
        print(f"    OOD Dağılım (n={ood_d['count']}) : Min={ood_d['min']:.4f} | Q1={ood_d['p25']:.4f} | Medyan={ood_d['median']:.4f} | Q3={ood_d['p75']:.4f} | Maks={ood_d['max']:.4f}")
        print()

    print(f"{LINE}")
    print("  4) Metodolojik Uyarılar ve Kısıtlar (Önemli)")
    print(LINE)
    print("  ⚠ 1. Keşif Amaçlı Doğrulama: Bu analiz aynı doğrulama verisi üzerinde yapılmıştır.")
    print("       Buradaki en yüksek AUROC değerini seçip doğrudan 'nihai üretim başarısı'")
    print("       olarak tanımlamak iyimser bir yanılsama (optimistic bias) yaratabilir.")
    print("  ⚠ 2. Otomatik Eşik Belirlenmemiştir: Hiçbir güven eşiği otomatik olarak seçilmemiş")
    print("       veya koda gömülmemiştir. Eşik optimizasyonu ayrı bir test/kalibrasyon süreci gerektirir.")
    print("  ⚠ 3. 'test' Bölümü Korundu: Hugging Face 'test' bölümü asla açılmamıştır.")

    # ── Dosya Kayıtları ───────────────────────────────────────────────────────

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. CSV Kaydı
    with open(COMPARISON_CSV, mode="w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "original_index",
            "split",
            "true_label",
            "predicted_class",
            "msp",
            "entropy",
            "margin",
            "energy_score",
            "sha256",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                "original_index": r["original_index"],
                "split": r["split"],
                "true_label": r["true_label"],
                "predicted_class": r["predicted_class"],
                "msp": f"{r['msp']:.8f}",
                "entropy": f"{r['entropy']:.8f}",
                "margin": f"{r['margin']:.8f}",
                "energy_score": f"{r['energy_score']:.8f}",
                "sha256": r["sha256"],
            })

    # 2. JSON Kaydı
    json_payload = {
        "metadata": {
            "dataset": DATASET_NAME,
            "dataset_split_used": "eval",
            "test_split_touched": False,
            "model_path": str(MODEL_PATH),
            "device": str(device),
            "id_sample_count": len(id_results),
            "ood_sample_count": len(ood_results),
            "total_sample_count": len(all_results),
            "best_epoch_in_checkpoint": checkpoint_info.get("epoch"),
            "best_val_loss_in_checkpoint": checkpoint_info.get("val_loss"),
            "best_val_acc_in_checkpoint": checkpoint_info.get("val_accuracy"),
        },
        "id_classification_performance": {
            "total_samples": id_total,
            "correct_samples": id_correct,
            "accuracy_pct": round(id_accuracy, 2),
            "per_class": per_class_stats,
        },
        "ood_method_comparison": method_reports,
        "methodological_notes": {
            "purpose": "Exploratory comparison of uncertainty / OOD detection scores.",
            "threshold_applied": None,
            "warning": (
                "Do not select thresholds or declare final production performance on the same "
                "development set used to explore these scores. Doing so creates optimistic bias."
            ),
        },
    }

    with open(COMPARISON_JSON, mode="w", encoding="utf-8") as f:
        json.dump(json_payload, f, ensure_ascii=False, indent=2)

    print(f"\n{DOUBLE_LINE}")
    print(f"  ✓ Çıktılar Başarıyla Kaydedildi:")
    print(f"    -> CSV : {COMPARISON_CSV}")
    print(f"    -> JSON: {COMPARISON_JSON}")
    print(f"{DOUBLE_LINE}\n")


# ── Giriş Noktası (Main) ──────────────────────────────────────────────────────


def main() -> None:
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — OOD Skor Yöntemleri Karşılaştırma Hazırlığı")
    print(DOUBLE_LINE)
    print(f"  ID Listesi    : {ID_EVAL_CSV}")
    print(f"  OOD Listesi   : {OOD_EVAL_CSV}")
    print(f"  Model Yolu    : {MODEL_PATH}")
    print(f"  Hedef CSV     : {COMPARISON_CSV}")
    print(f"  Hedef JSON    : {COMPARISON_JSON}")
    print(f"  Veri Seti     : {DATASET_NAME} (yalnızca eval)")
    print("  Not           : 'test' bölümü açılmaz veya incelenmez.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Kullanılan Cihaz: {device}")

    # 1. Modeli yükle
    print(f"\n{LINE}")
    print("  1) Modelin Yerel Checkpoint'ten Yüklenmesi")
    print(LINE)
    model, class_names, checkpoint_info = load_trained_model(MODEL_PATH, device)
    print(f"    ✓ Model mimarisi oluşturuldu (Sınıf sayısı: {len(class_names)}).")
    print(f"    ✓ Ağırlıklar yüklendi. Sınıflar: {class_names}")

    # 2. CSV dosyalarını oku ve doğrula
    print(f"\n{LINE}")
    print("  2) ID ve OOD Listelerinin Doğrulanması")
    print(LINE)
    id_records = load_and_validate_csv(ID_EVAL_CSV, split_type="ID")
    ood_records = load_and_validate_csv(OOD_EVAL_CSV, split_type="OOD")
    print(f"    ✓ ID listesi okundu  : {len(id_records)} örnek.")
    print(f"    ✓ OOD listesi okundu : {len(ood_records)} örnek.")

    verify_no_overlap(id_records, ood_records)
    print("    ✓ SHA-256 ve indeks ayrıklığı doğrulandı (ortak örnek yok).")

    # 3. Hugging Face 'eval' bölümünü yükle
    print(f"\n{LINE}")
    print("  3) Hugging Face 'eval' Bölümünün Yüklenmesi")
    print(LINE)
    try:
        hf_eval = load_dataset(
            DATASET_NAME,
            split="eval",
            cache_dir=str(CACHE_DIR),
        ).cast_column("image", DatasetImage(decode=False))
    except Exception as exc:
        print(f"\n  ❌ 'eval' bölümü yüklenemedi: {exc}")
        sys.exit(1)

    print(f"    ✓ 'eval' bölümü yüklendi ({len(hf_eval):,} örnek).")
    print("    ✓ 'test' bölümü açılmadı / yüklenmedi.")

    verify_indices(id_records, len(hf_eval), "ID")
    verify_indices(ood_records, len(hf_eval), "OOD")
    print("    ✓ İndekslerin 'eval' sınırları içinde olduğu doğrulandı.")

    label_names = None
    if hasattr(hf_eval.features.get("label"), "names"):
        label_names = hf_eval.features["label"].names

    verify_labels_with_dataset(id_records, hf_eval, label_names, "ID", class_names)
    verify_labels_with_dataset(ood_records, hf_eval, label_names, "OOD", class_names)
    print("    ✓ Tüm CSV etiketlerinin veri setiyle birebir uyumu doğrulandı.")

    # 4. Çıkarım ve Skor Hesaplama
    print(f"\n{LINE}")
    print("  4) Model Çıkarımı ve 4 Farklı OOD Skorunun Hesaplanması")
    print(LINE)
    print(f"    • ID örnekleri işleniyor ({len(id_records)} örnek)...")
    id_results = run_inference_and_compute_scores(model, id_records, hf_eval, class_names, device)

    print(f"    • OOD örnekleri işleniyor ({len(ood_records)} örnek)...")
    ood_results = run_inference_and_compute_scores(model, ood_records, hf_eval, class_names, device)

    # 5. Analiz, AUROC Karşılaştırması ve Çıktı Kaydı
    print(f"\n{LINE}")
    print("  5) Analiz ve Sonuçların Kaydedilmesi")
    print(LINE)
    analyze_and_export(
        id_results=id_results,
        ood_results=ood_results,
        class_names=class_names,
        checkpoint_info=checkpoint_info,
        device=device,
    )


if __name__ == "__main__":
    main()
