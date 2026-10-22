#!/usr/bin/env python3
"""
NutriAI — OOD (Bilinmeyen Yemek) Değerlendirme Scripti
======================================================
Bu script, 4 sınıflı MobileNetV3-Small modelimizin (biber_dolmasi, borek, manti, yaprak_sarma)
bilinmeyen yemekleri (Out-of-Distribution / OOD) tanıma ve ayırt etme performansını
Softmax güven skorları üzerinden değerlendirir.

Girdiler:
  - Bilinen Yemekler (In-Distribution / ID): 'ml/data/clean_eval.csv' (230 örnek)
  - Bilinmeyen Yemekler (Out-of-Distribution / OOD): 'ml/data/ood_eval.csv' (511 örnek)
  - Eğitilmiş Model: 'ml/models/mobilenetv3_small_baseline.pt'

Çıktılar:
  - 'ml/outputs/ood_predictions.csv': Örnek bazlı tahminler ve maksimum Softmax skorları.
  - 'ml/outputs/ood_metrics.json': Karşılaştırmalı istatistikler, AUROC ve eşik analizleri.

Önemli Metodolojik Sınırlar ve Uyarılar:
  1. Softmax skorları tam kalibre edilmiş gerçek güven olasılıkları değildir; model
     dağılım dışı girdilerde de yanıltıcı derecede yüksek skorlar üretebilir.
  2. Bu aşamada otomatik nihai bir eşik seçilmemiştir. Aynı geliştirme verisinde eşik
     belirleyip test etmek aşırı iyimser (optimistic bias / overfitting) sonuçlar doğurabilir.
  3. Bu analiz aynı veri kaynağından ('TurkishFoods-15') derlenmiş bir "yakın-OOD" (near-OOD)
     geliştirme çalışmasıdır; gerçek dünyada pizza, hamburger, suşi veya yemek dışı nesneler
     için ek testler gerekecektir.
  4. 'test' bölümü asla yüklenmez, açılmaz veya incelenmez.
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
PREDICTIONS_CSV = OUTPUT_DIR / "ood_predictions.csv"
METRICS_JSON = OUTPUT_DIR / "ood_metrics.json"

SAMPLE_THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
BATCH_SIZE = 32
IMAGE_SIZE = 224
CROP_SIZE = 256

LINE = "─" * 60
DOUBLE_LINE = "═" * 60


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


# ── Değerlendirme Veri Kümesi Sınıfı ──────────────────────────────────────────


class OODEvalDataset(Dataset):
    """Hem ID hem OOD örneklerini destekleyen genel PyTorch Dataset sınıfı."""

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
    Önceden eğitilmiş ağırlıkları internetten yeniden indirmeden, yerel checkpoint
    dosyasından MobileNetV3-Small modelini yükler.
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

    # Mimariyi sıfırdan kur (weights=None ile internetten indirme engellenir)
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


# ── CSV Doğrulama ve Yükleme ──────────────────────────────────────────────────


def load_and_validate_csv(csv_path: Path, split_type: str) -> list[dict]:
    """CSV dosyasını doğrular ve kayıtları döndürür."""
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
    # 1. SHA-256 çakışma denetimi
    id_hashes = {r["sha256"] for r in id_records}
    ood_hashes = {r["sha256"] for r in ood_records}
    common_hashes = id_hashes & ood_hashes

    if common_hashes:
        raise ValueError(
            f"❌ KRİTİK VERİ ÇAKIŞMASI: ID ve OOD listeleri arasında {len(common_hashes)} "
            f"adet ortak SHA-256 hash'i tespit edildi!\n"
            f"Değerlendirme başlatılamaz."
        )

    # 2. original_index çakışma denetimi
    id_indices = {r["original_index"] for r in id_records}
    ood_indices = {r["original_index"] for r in ood_records}
    common_indices = id_indices & ood_indices

    if common_indices:
        raise ValueError(
            f"❌ KRİTİK VERİ ÇAKIŞMASI: ID ve OOD listelerinde aynı 'original_index' değerine sahip "
            f"{len(common_indices)} adet örnek tespit edildi: {sorted(list(common_indices))[:10]}!\n"
            f"ID ve OOD kümeleri tamamen ayrık olmalıdır."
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
    birebir eşleştiğini ve sınıf kısıtlarına uyduğunu doğrular:
      - CSV etiketi ile veri seti etiketi farklıysa işlem durdurulur.
      - ID grubundaki tüm etiketlerin checkpoint'teki 4 sınıfa ait olduğu doğrulanır.
      - OOD grubundaki tüm etiketlerin bu 4 sınıfın dışında olduğu doğrulanır.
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
                    f"modelin checkpoint dosyasındaki 4 bilinen sınıf ({sorted(known_set)}) arasında bulunamadı!"
                )
        elif split_type == "OOD":
            if csv_label in known_set:
                raise ValueError(
                    f"❌ GEÇERSİZ OOD ETİKETİ: OOD listesindeki '{csv_label}' etiketi (indeks {orig_idx}) "
                    f"modelin bildiği 4 sınıftan birine ait! OOD grubu bilinen sınıfları içeremez."
                )


# ── İstatistik ve AUROC Hesaplama ────────────────────────────────────────────


def compute_distribution_stats(scores: list[float]) -> dict:
    """Skor listesi için ortalama, medyan, standart sapma, min ve maks hesaplar."""
    if not scores:
        return {"count": 0, "mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}

    sorted_s = sorted(scores)
    n = len(sorted_s)
    mean_val = sum(sorted_s) / n

    if n % 2 == 1:
        median_val = sorted_s[n // 2]
    else:
        median_val = (sorted_s[n // 2 - 1] + sorted_s[n // 2]) / 2.0

    variance = sum((x - mean_val) ** 2 for x in sorted_s) / n
    std_val = math.sqrt(variance)

    return {
        "count": n,
        "mean": float(mean_val),
        "median": float(median_val),
        "std": float(std_val),
        "min": float(sorted_s[0]),
        "max": float(sorted_s[-1]),
    }


def compute_auroc(y_true: list[int], y_scores: list[float]) -> float:
    """
    Ek üçüncü taraf kütüphane gerektirmeden Mann-Whitney U testi formülüyle
    ikili sınıflandırma AUROC (Area Under ROC) değerini hesaplar.
      y_true : 1 (ID - Pozitif), 0 (OOD - Negatif)
      y_scores: Maksimum Softmax skoru (tam hassasiyet)
    """
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = len(y_true) - n_pos

    if n_pos == 0 or n_neg == 0:
        return 0.0

    # Skor ve etiketleri skora göre küçükten büyüğe sırala
    paired = sorted(zip(y_scores, y_true), key=lambda x: x[0])

    # Eşit skorlar (ties) için ortalama sıra (rank) ata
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


# ── Çıkarım (Inference) Fonksiyonu ───────────────────────────────────────────


def run_inference(
    model: nn.Module,
    records: list[dict],
    hf_dataset,
    class_names: list[str],
    device: torch.device,
) -> list[dict]:
    """Verilen kayıt listesi için model tahminlerini ve Softmax skorlarını üretir."""
    eval_transform = transforms.Compose([
        transforms.Resize(CROP_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    dataset = OODEvalDataset(hf_dataset=hf_dataset, records=records, transform=eval_transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    results = []

    with torch.inference_mode():
        for images, batch_indices in dataloader:
            images = images.to(device)
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)
            max_probs, pred_indices = torch.max(probabilities, dim=1)

            for i, item_idx in enumerate(batch_indices.tolist()):
                rec = records[item_idx]
                top_prob = max_probs[i].item()
                top_class = class_names[pred_indices[i].item()]

                results.append({
                    "original_index": rec["original_index"],
                    "split": rec["split_type"],
                    "true_label": rec["label"],
                    "predicted_class": top_class,
                    "max_softmax": float(top_prob),
                    "sha256": rec["sha256"],
                })

    return results


# ── Raporlama ve Çıktı Kaydı ──────────────────────────────────────────────────


def evaluate_and_report(
    id_results: list[dict],
    ood_results: list[dict],
    model_checkpoint_info: dict,
) -> None:
    all_results = id_results + ood_results

    id_scores = [r["max_softmax"] for r in id_results]
    ood_scores = [r["max_softmax"] for r in ood_results]

    id_stats = compute_distribution_stats(id_scores)
    ood_stats = compute_distribution_stats(ood_scores)

    # AUROC Hesabı: ID = 1, OOD = 0
    y_true = [1] * len(id_scores) + [0] * len(ood_scores)
    y_scores = id_scores + ood_scores
    auroc_score = compute_auroc(y_true, y_scores)

    # Eşik Analizleri (%50, %60, %70, %80, %90, %95)
    threshold_metrics = []
    for tau in SAMPLE_THRESHOLDS:
        id_accepted = sum(1 for s in id_scores if s >= tau)
        ood_accepted = sum(1 for s in ood_scores if s >= tau)

        tpr = id_accepted / len(id_scores) if id_scores else 0.0
        fpr = ood_accepted / len(ood_scores) if ood_scores else 0.0

        threshold_metrics.append({
            "threshold": tau,
            "id_accepted_count": id_accepted,
            "id_total": len(id_scores),
            "id_acceptance_rate": float(tpr),
            "ood_false_accepted_count": ood_accepted,
            "ood_total": len(ood_scores),
            "ood_false_acceptance_rate": float(fpr),
        })

    # OOD Kategori Bazlı Dağılım
    ood_by_category = defaultdict(list)
    for r in ood_results:
        ood_by_category[r["true_label"]].append(r["max_softmax"])

    per_category_analysis = {}
    for cat in sorted(ood_by_category.keys()):
        c_scores = ood_by_category[cat]
        c_stats = compute_distribution_stats(c_scores)
        # Örnek referans eşiklerde (%70 ve %80) yanlış kabul oranları
        far_70 = sum(1 for s in c_scores if s >= 0.70) / len(c_scores) if c_scores else 0.0
        far_80 = sum(1 for s in c_scores if s >= 0.80) / len(c_scores) if c_scores else 0.0
        per_category_analysis[cat] = {
            "count": len(c_scores),
            "mean_score": c_stats["mean"],
            "median_score": c_stats["median"],
            "false_accept_rate_tau_70": float(far_70),
            "false_accept_rate_tau_80": float(far_80),
        }

    # ── Konsol Raporu Yazdırma ────────────────────────────────────────────────
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — OOD (Bilinmeyen Yemek) Değerlendirme Raporu")
    print(DOUBLE_LINE)

    # 1) Veri Dağılımı ve Skor İstatistikleri
    print(f"\n{LINE}")
    print("  1) Maksimum Softmax Skor Dağılımları Karşılaştırması")
    print(LINE)
    print(f"    {'Metrik':<20s}  {'ID (Bilinen 4 Sınıf)':>20s}  {'OOD (Bilinmeyen 11 Sınıf)':>24s}")
    print(f"    {'-'*20}  {'-'*20}  {'-'*24}")
    print(f"    {'Örnek Sayısı':<20s}  {id_stats['count']:>20,d}  {ood_stats['count']:>24,d}")
    print(f"    {'Ortalama Skor':<20s}  {id_stats['mean']:>20.4f}  {ood_stats['mean']:>24.4f}")
    print(f"    {'Medyan Skor':<20s}  {id_stats['median']:>20.4f}  {ood_stats['median']:>24.4f}")
    print(f"    {'Standart Sapma':<20s}  {id_stats['std']:>20.4f}  {ood_stats['std']:>24.4f}")
    print(f"    {'En Düşük Skor':<20s}  {id_stats['min']:>20.4f}  {ood_stats['min']:>24.4f}")
    print(f"    {'En Yüksek Skor':<20s}  {id_stats['max']:>20.4f}  {ood_stats['max']:>24.4f}")

    # 2) AUROC Metriği
    print(f"\n{LINE}")
    print("  2) ID / OOD Ayrım Performansı (AUROC Metriği)")
    print(LINE)
    print(f"    🎯 AUROC Skoru: {auroc_score:.4f}  (Rastgele Tahmin: 0.5000, Mükemmel: 1.0000)")

    # 3) Eşik Analizleri Tablosu
    print(f"\n{LINE}")
    print("  3) Örnek Eşik Analizi (Threshold Trade-off)")
    print(LINE)
    print(f"    {'Eşik (τ)':<10s}  {'ID Kabul Oranı (TPR)':>22s}  {'OOD Yanlış Kabul (FPR)':>24s}")
    print(f"    {'-'*10}  {'-'*22}  {'-'*24}")
    for tm in threshold_metrics:
        tau_str = f"%{int(tm['threshold'] * 100):02d}"
        tpr_str = f"%{tm['id_acceptance_rate'] * 100:>6.2f} ({tm['id_accepted_count']}/{tm['id_total']})"
        fpr_str = f"%{tm['ood_false_acceptance_rate'] * 100:>6.2f} ({tm['ood_false_accepted_count']}/{tm['ood_total']})"
        print(f"    {tau_str:<10s}  {tpr_str:>22s}  {fpr_str:>24s}")

    # 4) Kategori Bazlı OOD Davranışı
    print(f"\n{LINE}")
    print("  4) OOD Kategorisi Başına Maksimum Skor ve Yanlış Kabul")
    print(LINE)
    print(f"    {'Kategori':<20s} {'Örnek':>6s} {'Ortalama':>10s} {'Medyan':>10s} {'FPR (τ=0.70)':>14s} {'FPR (τ=0.80)':>14s}")
    print(f"    {'-'*20} {'-'*6} {'-'*10} {'-'*10} {'-'*14} {'-'*14}")
    for cat, c_info in per_category_analysis.items():
        print(
            f"    {cat:<20s} "
            f"{c_info['count']:>6d} "
            f"{c_info['mean_score']:>10.4f} "
            f"{c_info['median_score']:>10.4f} "
            f"%{c_info['false_accept_rate_tau_70']*100:>12.2f} "
            f"%{c_info['false_accept_rate_tau_80']*100:>12.2f}"
        )

    # 5) Kaydedilen Dosyalar
    print(f"\n{LINE}")
    print("  5) Kaydedilen Çıktı Dosyaları")
    print(LINE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # CSV Kaydet
    with open(PREDICTIONS_CSV, mode="w", newline="", encoding="utf-8") as f:
        fieldnames = ["original_index", "split", "true_label", "predicted_class", "max_softmax", "sha256"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    print(f"    ✓ Tahmin Listesi   : {PREDICTIONS_CSV} ({len(all_results):,} satır)")

    # JSON Kaydet
    json_payload = {
        "analysis_type": "near_ood_evaluation",
        "dataset_name": DATASET_NAME,
        "split_evaluated": "eval",
        "id_sample_count": len(id_scores),
        "ood_sample_count": len(ood_scores),
        "auroc": auroc_score,
        "id_distribution_stats": id_stats,
        "ood_distribution_stats": ood_stats,
        "threshold_tradeoff_analysis": threshold_metrics,
        "per_ood_category_analysis": per_category_analysis,
        "model_checkpoint": {
            "epoch": model_checkpoint_info.get("epoch"),
            "val_accuracy": model_checkpoint_info.get("val_accuracy"),
            "best_val_loss": model_checkpoint_info.get("best_val_loss"),
        },
        "methodological_caveats": [
            "Softmax skorları kalibre edilmiş gerçek güven olasılıkları değildir; model OOD örneklerde de yüksek güven gösterebilir.",
            "Bu değerlendirmede herhangi bir eşik otomatik olarak nihai karar şeklinde seçilmemiştir; aynı geliştirme verisinde eşik seçip performans raporlamak aşırı iyimser (optimistic bias / overfitting) sonuçlar verebilir.",
            "Bu çalışma aynı veri kaynağından oluşturulmuş near-OOD geliştirme analizidir. Pizza, suşi, hamburger veya yemek dışı nesneler gibi uzak dağılım (far-OOD) girdiler için ayrı eşik doğrulamaları yapılmalıdır.",
        ],
    }

    with open(METRICS_JSON, mode="w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2, ensure_ascii=False)
    print(f"    ✓ Metrik Özeti JSON: {METRICS_JSON}")

    # 6) Metodolojik Uyarılar ve Sonuç
    print(f"\n{LINE}")
    print("  ⚠  METODOLOJİK BİLGİLENDİRME VE UYARILAR")
    print(LINE)
    print(
        "  1. Kalibrasyon Uyarısı:\n"
        "     Softmax çıktıları tam kalibre edilmiş olasılıklar değildir. Modelin\n"
        "     bilmediği bir yemekte dahi %90+ skor üretmesi mümkündür (aşırı özgüven).\n\n"
        "  2. Otomatik Eşik Seçilmemesi (Optimistic Bias):\n"
        "     Bu script herhangi bir eşiği nihai karar olarak kilitlemez. Eşiğin aynı\n"
        "     geliştirme verisi üzerinde seçilip hemen başarı olarak sunulması iyimser\n"
        "     yanılsamaya (overfitting) yol açabilir. Eşik seçimi bağımsız bir doğrulama\n"
        "     protokolüyle belirlenmelidir.\n\n"
        "  3. Yakın Dağılım (Near-OOD) Doğası:\n"
        "     İncelenen 11 sınıf aynı veri setinin ('TurkishFoods-15') diğer Türk yemekleridir.\n"
        "     Gerçek dünyadaki farklı mutfaklar (pizza, suşi vb.) ve yemek dışı nesneler (far-OOD)\n"
        "     için davranış farklılık gösterecektir."
    )
    print(f"{DOUBLE_LINE}\n")


# ── Giriş Noktası ────────────────────────────────────────────────────────────


def main() -> None:
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — OOD Değerlendirme Süreci")
    print(DOUBLE_LINE)
    print(f"  Veri seti          : {DATASET_NAME}")
    print(f"  Önbellek dizini    : {CACHE_DIR}")
    print(f"  İncelenen bölüm    : eval (yalnızca)")
    print("  Not                : 'test' bölümü denetime/eğitime dahil edilmez.")

    # 1. Cihaz tespiti
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        device_desc = f"GPU ({torch.cuda.get_device_name(0)})"
    else:
        device_desc = "CPU"
    print(f"  Hesaplama Cihazı   : {device_desc}")

    # 2. CSV listelerinin doğrulanması
    print(f"\n{LINE}")
    print("  1) ID ve OOD CSV Listelerinin Doğrulanması")
    print(LINE)
    try:
        id_records = load_and_validate_csv(ID_EVAL_CSV, "ID")
        ood_records = load_and_validate_csv(OOD_EVAL_CSV, "OOD")
        verify_no_overlap(id_records, ood_records)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n  {exc}")
        sys.exit(1)

    print(f"    ✓ ID listesi yüklendi  (clean_eval.csv) : {len(id_records):,} örnek")
    print(f"    ✓ OOD listesi yüklendi (ood_eval.csv)   : {len(ood_records):,} örnek")
    print("    ✓ SHA-256 ve indeks çakışma denetimi: Sıfır ortak görsel ve indeks doğrulandı.")

    # 3. Yalnızca 'eval' bölümünü yükle
    print(f"\n{LINE}")
    print("  2) Hugging Face Önbelleğinden 'eval' Bölümünün Yüklenmesi")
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

    print(f"    ✓ 'eval' bölümü yüklendi ({len(hf_eval):,} toplam örnek).")
    print("    ✓ 'test' bölümü açılmadı / yüklenmedi.")

    # İndekslerin sınır kontrolü
    try:
        verify_indices(id_records, len(hf_eval), "ID")
        verify_indices(ood_records, len(hf_eval), "OOD")
    except IndexError as exc:
        print(f"\n  {exc}")
        sys.exit(1)
    print("    ✓ ID ve OOD indekslerinin 'eval' sınırları içinde olduğu doğrulandı.")

    # 4. Modeli yükle
    print(f"\n{LINE}")
    print("  3) Eğitilmiş Modelin Yüklenmesi")
    print(LINE)
    try:
        model, class_names, checkpoint = load_trained_model(MODEL_PATH, device)
    except Exception as exc:
        print(f"\n  {exc}")
        sys.exit(1)

    print(f"    ✓ Model mimarisi yüklendi: MobileNetV3-Small ({len(class_names)} sınıf)")
    print(f"    ✓ Tanımlı sınıflar: {', '.join(class_names)}")
    print("    ✓ Önceden eğitilmiş ağırlıklar internetten yeniden indirilmedi.")

    # 5. CSV etiketlerinin gerçek veri seti ve model sınıflarıyla doğrulanması
    print(f"\n{LINE}")
    print("  4) CSV Etiketlerinin Gerçek Veri Setiyle Doğrulanması")
    print(LINE)
    label_names = None
    if hasattr(hf_eval, "features") and "label" in hf_eval.features:
        feat = hf_eval.features["label"]
        if hasattr(feat, "names"):
            label_names = feat.names

    try:
        verify_labels_with_dataset(id_records, hf_eval, label_names, "ID", class_names)
        verify_labels_with_dataset(ood_records, hf_eval, label_names, "OOD", class_names)
    except ValueError as exc:
        print(f"\n  {exc}")
        sys.exit(1)
    print("    ✓ ID etiketleri doğrulandı: Tümü modelin 4 sınıfına ait ve veri setiyle eşleşiyor.")
    print("    ✓ OOD etiketleri doğrulandı: Tümü model sınıflarının dışında ve veri setiyle eşleşiyor.")

    # 6. Çıkarım yürüt
    print(f"\n{LINE}")
    print("  5) Tahminlerin ve Skorların Hesaplanması")
    print(LINE)
    print(f"    • ID grubu ({len(id_records):,} örnek) tahmin ediliyor...")
    id_results = run_inference(model, id_records, hf_eval, class_names, device)

    print(f"    • OOD grubu ({len(ood_records):,} örnek) tahmin ediliyor...")
    ood_results = run_inference(model, ood_records, hf_eval, class_names, device)

    # 7. Değerlendir, analiz et ve kaydet
    evaluate_and_report(
        id_results=id_results,
        ood_results=ood_results,
        model_checkpoint_info=checkpoint,
    )


if __name__ == "__main__":
    main()
