#!/usr/bin/env python3
"""
NutriAI — 25 Sınıflı Model İçin 600 Örnekli Kapsamlı OOD Değerlendirme Scripti
================================================================================
Bu script, 25 sınıflı MobileNetV3-Small modelimizin (TurkishFoods-25)
tanımadığı yemekleri (Out-of-Distribution / OOD) tespit edebilme yeteneğini
10 kategori ve 600 doğrulanmış yerel PNG görseli üzerinde üç farklı
belirsizlik ve güven skoru yöntemiyle karşılaştırmalı olarak değerlendirir:

  1. Maximum Softmax Probability (MSP):
     - Formül: MSP(x) = max_i p_i (Softmax tepe olasılığı)
     - Yön: Yüksek MSP -> ID (modelin en olası sınıfa atadığı güven)
     - Pozitif Sınıf: ID (1), OOD (0)

  2. Negatif Softmax Entropisi (Negative Entropy):
     - Ham Entropi Formülü: H(p) = - sum_{i=1}^C p_i * ln(p_i)
     - Yön: Düşük entropi -> yüksek güven (ID).
     - ID-yönlü AUROC skoru için: S_Entropy = -H(p) (negatif entropi)

  3. LogSumExp Enerji Skoru (Energy Score, T=1):
     - Serbest Enerji Formülü: E(x; T=1) = -ln sum_{i=1}^C exp(z_i) = -LogSumExp(z)
     - Yön: Veri yoğunluğu yüksek (ID) örnekler düşük serbest enerjiye sahiptir.
     - ID-yönlü OOD dedektörü skoru için: S_Energy = -E(x) = LogSumExp(z)

Önemli Metodolojik İlkeler ve Güvenlik Önlemleri:
  1. 600 Örnekli Genişletilmiş OOD Kümeleri (Dinamik Hesaplama):
     - OOD veri seti 10 kategori (7 Uzak-OOD: french_fries, hamburger, hot_dog,
       pizza, sushi, tacos, waffles; 3 Yakın-OOD: caesar_salad, lasagna,
       spaghetti_bolognese), her birinde 60 doğrulanmış PNG olmak üzere toplam
       600 görselden oluşur.
     - Kategori adları, örnek sayıları ve grup dağılımları CSV dosyasından
       dinamik olarak hesaplanır.
  2. Eski 300 Fotoğraflık Ön Değerlendirme ile Metodolojik Karşılaştırma:
     - İlk 300 fotoğrafla (5 kategori) elde edilen %89,80 Energy AUROC ve %58,33 FPR95
       sonucu bir "ön değerlendirme" niteliğindedir.
     - Yeni 600 fotoğraflık sonuçlar bu önceki referans ile metodolojik olarak
       karşılaştırılır; ancak henüz nihai dış genelleme (generalization) iddiasında
       bulunulmaz.
     - Eski rapor dosyaları ('ood_25class_predictions.csv' ve 'ood_25class_evaluation.json')
       kesinlikle korunur; yeni çıktılar ayrı '600' sonekli dosyalara yazılır.
  3. Henüz Karar Eşiği Belirlenmemiştir:
     - Geliştirme kümesinde eşik seçip test etmek aşırı iyimser (optimistic bias)
       sonuçlar doğuracağından bu aşamada sabit bir OOD reddetme eşiği belirlenmemiştir.
  4. Veri Bütünlüğü ve Sıfır Sızıntı (Zero-Leakage):
     - OOD görselleri yerel diskten ('ml/data/ood_images_25/*.png') okunur;
       Food-101 tekrar indirilmez.
     - Tüm 600 OOD görselinin diskteki varlığı ve SHA-256 bütünlüğü doğrulanır.
     - OOD hash'lerinin hem 'clean_eval_25.csv' (1.145) hem de 'clean_train_25.csv' (8.507)
       ile tam olarak ayrık olduğu teyit edilir.
  5. Yalnızca 'eval' Bölümü Kullanımı:
     - ID örnekleri yalnızca TurkishFoods-25 'eval' bölümünden ('clean_eval_25.csv',
       1.145 örnek) okunur; 'test' bölümüne kesinlikle dokunulmaz.
  6. Metrikler:
     - AUROC: Mann-Whitney U testi (midpoint tie-breaking) ile hesaplanır.
     - FPR@95% TPR: ID kabul oranının en az %95 olduğu eşik değerindeki
       yanlış OOD kabul oranı (False Positive Rate) hesaplanır.
"""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time

from datasets import Image as DatasetImage, load_dataset
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import torchvision.transforms as transforms

# ── Yapılandırma ve Sabitler ──────────────────────────────────────────────────

DATASET_NAME = "yunusserhat/TurkishFoods-25"
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "hf_cache"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "mobilenetv3_small_25class.pt"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

ID_EVAL_CSV = DATA_DIR / "clean_eval_25.csv"
ID_TRAIN_CSV = DATA_DIR / "clean_train_25.csv"
OOD_EVAL_CSV = DATA_DIR / "ood_eval_25.csv"
OOD_IMAGES_DIR = DATA_DIR / "ood_images_25"

# Korunması gereken eski 300 fotoğraflık raporlar
BASELINE_300_PREDICTIONS_CSV = OUTPUT_DIR / "ood_25class_predictions.csv"
BASELINE_300_EVALUATION_JSON = OUTPUT_DIR / "ood_25class_evaluation.json"

# Yeni 600 fotoğraflık değerlendirme çıktıları
PREDICTIONS_CSV = OUTPUT_DIR / "ood_25class_600_predictions.csv"
EVALUATION_JSON = OUTPUT_DIR / "ood_25class_600_evaluation.json"

IMAGE_SIZE = 224
CROP_SIZE = 256
DEFAULT_BATCH_SIZE = 32

LINE = "─" * 74
DOUBLE_LINE = "═" * 74

# Modelimizin 25 Sınıf Listesi (Sabit alfabetik sıra)
EXPECTED_25_CLASSES = [
    "asure", "baklava", "biber_dolmasi", "borek", "cig_kofte",
    "enginar", "et_sote", "gozleme", "hamsi", "hunkar_begendi",
    "icli_kofte", "ispanak", "izmir_kofte", "karniyarik", "kebap",
    "kisir", "kuru_fasulye", "lahmacun", "lokum", "manti",
    "mucver", "pirinc_pilavi", "simit", "taze_fasulye", "yaprak_sarma",
]


# ── Görsel Okuma ve Hash Yardımcıları ─────────────────────────────────────────


def _image_hash(img: Image.Image) -> str | None:
    """Görselin ham piksel verisinden RGB PNG normalizasyonlu SHA-256 özeti üretir."""
    try:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return hashlib.sha256(buf.getvalue()).hexdigest()
    except Exception:
        return None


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


# ── PyTorch Dataset Sınıfları ─────────────────────────────────────────────────


class TurkishFoods25EvalDataset(Dataset):
    """TurkishFoods-25 Hugging Face 'eval' bölümü için bellek kontrollü Dataset."""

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


class LocalOODEvalDataset(Dataset):
    """Yerel diskteki PNG OOD fotoğrafları ('ood_images_25/') için Dataset."""

    def __init__(self, records: list[dict], base_data_dir: Path, transform=None):
        self.records = records
        self.base_data_dir = base_data_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        full_path = self.base_data_dir / rec["image_path"]

        with Image.open(full_path) as opened_img:
            rgb_img = opened_img.convert("RGB")
            if self.transform is not None:
                tensor_img = self.transform(rgb_img)
            else:
                tensor_img = rgb_img

        return tensor_img, idx


# ── Model Yükleme ─────────────────────────────────────────────────────────────


def load_trained_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, list[str], dict]:
    """
    Yerel checkpoint dosyasından 25 sınıflı MobileNetV3-Small modelini yükler.
    weights=None kullanılarak internetten model ağırlığı indirilmesi kesinlikle engellenir.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"❌ Model checkpoint dosyası bulunamadı:\n  -> {checkpoint_path}\n"
            f"Lütfen önce 'ml/train_25class.py' scriptini çalıştırarak modeli eğitin."
        )

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    except Exception as exc:
        raise RuntimeError(f"❌ Checkpoint dosyası okunamadı veya bozuk: {exc}")

    class_names = checkpoint.get("class_names")
    if not class_names or not isinstance(class_names, list):
        raise ValueError(
            "❌ Checkpoint içerisinde geçerli bir 'class_names' listesi bulunamadı!"
        )

    num_classes = len(class_names)
    if num_classes != len(EXPECTED_25_CLASSES):
        raise ValueError(
            f"❌ Sınıf sayısı uyuşmazlığı: Checkpoint içinde {num_classes} sınıf tanımlı, "
            f"beklenen 25 sınıftır!"
        )

    if set(class_names) != set(EXPECTED_25_CLASSES):
        missing = set(EXPECTED_25_CLASSES) - set(class_names)
        unexpected = set(class_names) - set(EXPECTED_25_CLASSES)
        raise ValueError(
            f"❌ Checkpoint sınıf listesi beklenen 25 sınıfla uyuşmuyor!\n"
            f"   Eksik sınıflar: {sorted(missing)}\n"
            f"   Beklenmeyen sınıflar: {sorted(unexpected)}"
        )

    # Mimariyi sıfırdan kur (weights=None ile internetten indirme yapılmaz)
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


# ── CSV Okuma, Doğrulama ve Sızıntı Denetimleri ────────────────────────────────


def load_id_records(csv_path: Path) -> list[dict]:
    """clean_eval_25.csv dosyasını okur ve doğrular."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"❌ ID değerlendirme CSV dosyası bulunamadı: {csv_path}")

    records = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"original_index", "label", "sha256"}
        fieldnames = set(reader.fieldnames or [])
        if not required_cols.issubset(fieldnames):
            raise ValueError(f"❌ {csv_path.name} dosyasında gerekli sütunlar eksik: {required_cols - fieldnames}")

        for row_num, row in enumerate(reader, start=2):
            idx_str = (row.get("original_index") or "").strip()
            label = (row.get("label") or "").strip()
            sha = (row.get("sha256") or "").strip().lower()

            if not idx_str or not label or not sha:
                raise ValueError(f"❌ {csv_path.name} satır {row_num}: Eksik alan tespit edildi: {row}")

            records.append({
                "original_index": int(idx_str),
                "label": label,
                "sha256": sha,
                "split_type": "ID",
                "ood_type": "id",
                "image_path": None,
            })

    if not records:
        raise ValueError(f"❌ {csv_path.name} dosyası boş!")

    return records


def load_and_verify_ood_records(csv_path: Path, base_data_dir: Path) -> list[dict]:
    """
    ood_eval_25.csv dosyasını okur, yerel PNG dosyalarının varlığını ve
    diskteki dosyaların SHA-256 hash bütünlüğünü doğrular.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"❌ OOD değerlendirme CSV dosyası bulunamadı: {csv_path}")

    records = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"original_index", "label", "sha256", "ood_type", "image_path"}
        fieldnames = set(reader.fieldnames or [])
        if not required_cols.issubset(fieldnames):
            raise ValueError(f"❌ {csv_path.name} dosyasında gerekli sütunlar eksik: {required_cols - fieldnames}")

        for row_num, row in enumerate(reader, start=2):
            idx_str = (row.get("original_index") or "").strip()
            label = (row.get("label") or "").strip()
            sha = (row.get("sha256") or "").strip().lower()
            ood_type = (row.get("ood_type") or "").strip()
            img_rel_path = (row.get("image_path") or "").strip()

            if not idx_str or not label or not sha or not img_rel_path:
                raise ValueError(f"❌ {csv_path.name} satır {row_num}: Eksik alan tespit edildi: {row}")

            full_img_path = base_data_dir / img_rel_path
            if not full_img_path.is_file():
                raise FileNotFoundError(
                    f"❌ OOD GÖRSELİ BULUNAMADI: Satır {row_num} için beklenen dosya diskte yok:\n"
                    f"  -> {full_img_path}"
                )

            # Diskteki PNG dosyasının SHA-256 bütünlüğünü doğrula
            try:
                with Image.open(full_img_path) as opened_img:
                    disk_sha = _image_hash(opened_img)
            except Exception as exc:
                raise RuntimeError(f"❌ OOD görseli okunamadı ({full_img_path}): {exc}")

            if disk_sha != sha:
                raise ValueError(
                    f"❌ OOD DOSYA BÜTÜNLÜK HATASI: {full_img_path.name} için CSV'deki hash '{sha}' "
                    f"ile diskteki dosyadan hesaplanan '{disk_sha}' uyuşmuyor!"
                )

            records.append({
                "original_index": int(idx_str),
                "label": label,
                "sha256": sha,
                "split_type": "OOD",
                "ood_type": ood_type,
                "image_path": img_rel_path,
            })

    if not records:
        raise ValueError(f"❌ {csv_path.name} dosyası boş!")

    return records


def verify_cross_dataset_leakage(
    ood_records: list[dict],
    id_eval_records: list[dict],
    train_csv_path: Path,
) -> None:
    """
    OOD hash'lerinin hem 'clean_eval_25.csv' hem de 'clean_train_25.csv'
    listeleriyle tamamen ayrık olduğunu (sıfır sızıntı) doğrular.
    """
    ood_hashes = {r["sha256"] for r in ood_records}
    id_eval_hashes = {r["sha256"] for r in id_eval_records}

    # 1. OOD vs ID Eval Çakışması
    eval_conflicts = ood_hashes & id_eval_hashes
    if eval_conflicts:
        raise ValueError(
            f"❌ KRİTİK VERİ ÇAKIŞMASI: OOD ve 25 sınıflı doğrulama (eval) listesi arasında "
            f"{len(eval_conflicts)} adet ortak SHA-256 hash'i tespit edildi!"
        )

    # 2. OOD vs ID Train Çakışması
    if not train_csv_path.is_file():
        raise FileNotFoundError(f"❌ 25 sınıflı eğitim listesi bulunamadı: {train_csv_path}")

    train_hashes = set()
    with open(train_csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sha = (row.get("sha256") or "").strip().lower()
            if sha:
                train_hashes.add(sha)

    train_conflicts = ood_hashes & train_hashes
    if train_conflicts:
        raise ValueError(
            f"❌ KRİTİK VERİ SIZINTISI: OOD ve 25 sınıflı eğitim (train) listesi arasında "
            f"{len(train_conflicts)} adet ortak SHA-256 hash'i tespit edildi!"
        )


def verify_id_eval_hf_dataset(
    records: list[dict],
    hf_dataset,
    class_names: list[str],
) -> None:
    """ID eval kayıtlarının Hugging Face veri setindeki indeks ve etiketlerle eşleştiğini doğrular."""
    dataset_len = len(hf_dataset)
    label_names = None
    if hasattr(hf_dataset, "features") and "label" in hf_dataset.features:
        feat = hf_dataset.features["label"]
        if hasattr(feat, "names") and feat.names:
            label_names = list(feat.names)

    known_set = set(class_names)

    for rec in records:
        orig_idx = rec["original_index"]
        if orig_idx < 0 or orig_idx >= dataset_len:
            raise IndexError(
                f"❌ ID İndeks sınır dışı: {orig_idx} (Veri seti boyutu: {dataset_len:,})"
            )

        example = hf_dataset[orig_idx]
        actual_label = _resolve_label(example, label_names)
        if rec["label"] != actual_label:
            raise ValueError(
                f"❌ ID ETİKET UYUŞMAZLIĞI: İndeks {orig_idx} için CSV etiketi '{rec['label']}', "
                f"fakat veri setindeki etiket '{actual_label}'!"
            )

        if rec["label"] not in known_set:
            raise ValueError(
                f"❌ GEÇERSİZ ID ETİKETİ: '{rec['label']}' 25 bilinen sınıf arasında bulunmuyor!"
            )


# ── İstatistik, AUROC ve FPR@95% TPR Hesaplama ────────────────────────────────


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

    paired = sorted(zip(y_scores, y_true), key=lambda x: x[0])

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

    rank_sum_pos = sum(ranks[idx] for idx, (_, y) in enumerate(paired) if y == 1)
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    auroc = u_stat / (n_pos * n_neg)
    return float(auroc)


def compute_fpr95(id_scores: list[float], ood_scores: list[float]) -> tuple[float, float]:
    """
    %95 TPR (True Positive Rate) noktasındaki FPR (False Positive Rate) değerini hesaplar.
    Skorlar: Yüksek skor = ID olma ihtimali yüksek (ID-yönlü).

    1. ID skorları küçükten büyüğe sıralanır.
    2. ID örneklerinin en az %95'ini kapsayacak en düşük eşik (tau_95) belirlenir:
       tau_95 = id_scores[k], burada k = floor(0.05 * N_id).
    3. Belirlenen tau_95 eşiğinde veya üzerinde kalan OOD örneklerinin oranı hesaplanır:
       FPR = sum(s >= tau_95 for s in ood_scores) / N_ood.

    Dönüş: (fpr95_oranı, tau_95_eşiği)
    """
    if not id_scores or not ood_scores:
        return 0.0, 0.0

    sorted_id = sorted(id_scores)
    n_id = len(sorted_id)
    k = int(math.floor(0.05 * n_id))
    tau_95 = sorted_id[k]

    ood_false_accepted = sum(1 for s in ood_scores if s >= tau_95)
    fpr95 = ood_false_accepted / len(ood_scores)
    return float(fpr95), float(tau_95)


# ── Önceki 300 Örnekli Ön Değerlendirme Raporunu Yükleme ───────────────────────


def load_previous_baseline_summary(baseline_json_path: Path) -> dict | None:
    """Eski 300 fotoğraflık ön değerlendirme JSON dosyasından özet metrikleri okur."""
    if not baseline_json_path.is_file():
        return None

    try:
        with open(baseline_json_path, mode="r", encoding="utf-8") as f:
            data = json.load(f)

        groups = data.get("group_evaluation_metrics", {})
        baseline_summary = {
            "source_file": baseline_json_path.name,
            "total_ood_samples": data.get("ood_dataset_summary", {}).get("total_ood_samples", 300),
            "category_count": data.get("ood_dataset_summary", {}).get("category_count", 5),
            "categories": data.get("ood_dataset_summary", {}).get("categories", []),
            "groups": {},
        }

        for g_key in ["all_ood", "far_ood", "near_ood"]:
            if g_key in groups:
                g_info = groups[g_key]
                baseline_summary["groups"][g_key] = {
                    "title": g_info.get("title"),
                    "sample_count": g_info.get("sample_count"),
                    "methods": {},
                }
                for m_key, m_val in g_info.get("methods", {}).items():
                    baseline_summary["groups"][g_key]["methods"][m_key] = {
                        "auroc_pct": m_val.get("auroc_pct"),
                        "fpr95_pct": m_val.get("fpr95_pct"),
                    }

        return baseline_summary
    except Exception:
        return None


# ── Çıkarım ve Skor Hesaplama Döngüsü ─────────────────────────────────────────


def run_inference_on_loader(
    model: nn.Module,
    loader: DataLoader,
    records: list[dict],
    class_names: list[str],
    device: torch.device,
) -> list[dict]:
    """
    Verilen DataLoader üzerinden tek bir geçişle logits, MSP, ham entropi,
    negatif entropi ve LogSumExp enerji skorlarını tam hassasiyetle hesaplar.
    """
    results = []

    with torch.inference_mode():
        for images, batch_indices in loader:
            images = images.to(device)
            logits = model(images)  # [B, 25]

            probs = torch.softmax(logits, dim=1)  # [B, 25]
            sorted_probs, sorted_indices = torch.sort(probs, dim=1, descending=True)

            # 1. MSP: En yüksek sınıf olasılığı
            top1_probs = sorted_probs[:, 0]
            pred_indices = sorted_indices[:, 0]

            # 2. Ham Entropi: H(p) = -sum(p * ln(p))
            clamped_probs = torch.clamp(probs, min=1e-12)
            entropies = -torch.sum(probs * torch.log(clamped_probs), dim=1)

            # 3. Negatif Entropi: -H(p) (ID-yönlü, yüksek = ID)
            neg_entropies = -entropies

            # 4. LogSumExp Enerji Skoru: -E(x) = LogSumExp(logits)
            energy_scores = torch.logsumexp(logits, dim=1)

            for i, item_idx in enumerate(batch_indices.tolist()):
                rec = records[item_idx]
                top_class = class_names[pred_indices[i].item()]
                is_correct = (rec["label"] == top_class) if rec["split_type"] == "ID" else False

                results.append({
                    "original_index": rec["original_index"],
                    "split_type": rec["split_type"],
                    "ood_type": rec["ood_type"],
                    "true_label": rec["label"],
                    "predicted_class": top_class,
                    "predicted_correct": is_correct,
                    "msp": float(top1_probs[i].item()),
                    "raw_entropy": float(entropies[i].item()),
                    "negative_entropy": float(neg_entropies[i].item()),
                    "energy_score": float(energy_scores[i].item()),
                    "sha256": rec["sha256"],
                    "image_path": rec.get("image_path"),
                })

    return results


# ── Değerlendirme Analizi ve Çıktı Üretimi ─────────────────────────────────────


def evaluate_and_export_ood(
    id_results: list[dict],
    ood_results: list[dict],
    class_names: list[str],
    checkpoint_info: dict,
    device: torch.device,
) -> None:
    """
    ID ve OOD skorlarını analiz eder; AUROC ve FPR@95% TPR değerlerini tüm OOD,
    Far-OOD ve Near-OOD grupları ile dinamik kategori bazında hesaplar;
    ayrı 600-örnekli CSV ve JSON çıktıları üretir.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. ID Sınıflandırma Doğruluğu Kontrolü
    id_correct = sum(1 for r in id_results if r["predicted_correct"])
    id_total = len(id_results)
    id_accuracy = (id_correct / id_total) * 100.0 if id_total > 0 else 0.0

    # 2. Gruplara Ayırma (Dinamik)
    all_ood = ood_results
    far_ood = [r for r in ood_results if r["ood_type"] == "far_ood"]
    near_ood = [r for r in ood_results if r["ood_type"] == "near_ood"]

    far_cats = sorted({r["true_label"] for r in far_ood})
    near_cats = sorted({r["true_label"] for r in near_ood})

    ood_groups = [
        (f"Tüm OOD (All OOD - {len(all_ood):,} örnek)", all_ood, "all_ood"),
        (f"Uzak-OOD (Far-OOD - {len(far_ood):,} örnek)", far_ood, "far_ood"),
        (f"Yakın-OOD (Near-OOD - {len(near_ood):,} örnek)", near_ood, "near_ood"),
    ]

    # Değerlendirilecek Skor Yöntemleri
    methods = [
        {
            "id": "msp",
            "name": "Maximum Softmax Probability (MSP)",
            "score_key": "msp",
            "direction": "Yüksek MSP -> ID",
        },
        {
            "id": "negative_entropy",
            "name": "Negatif Softmax Entropisi (-Entropy)",
            "score_key": "negative_entropy",
            "direction": "Yüksek Negatif Entropi (Düşük Belirsizlik) -> ID",
        },
        {
            "id": "energy_score",
            "name": "LogSumExp Enerji Skoru (-Free Energy, T=1)",
            "score_key": "energy_score",
            "direction": "Yüksek Enerji Skoru (Düşük Serbest Enerji) -> ID",
        },
    ]

    # 3. Grup Bazlı Metrik Hesaplamaları
    group_eval_results = {}

    for group_title, subset_ood, group_key in ood_groups:
        if not subset_ood:
            continue

        y_true = [1] * len(id_results) + [0] * len(subset_ood)
        group_methods_res = {}

        for m in methods:
            s_key = m["score_key"]
            id_scores = [r[s_key] for r in id_results]
            ood_scores = [r[s_key] for r in subset_ood]
            all_scores = id_scores + ood_scores

            auroc_val = compute_auroc(y_true, all_scores)
            fpr95_val, tau95_val = compute_fpr95(id_scores, ood_scores)

            group_methods_res[m["id"]] = {
                "name": m["name"],
                "auroc": float(auroc_val),
                "auroc_pct": round(auroc_val * 100.0, 2),
                "fpr95": float(fpr95_val),
                "fpr95_pct": round(fpr95_val * 100.0, 2),
                "threshold_at_95tpr": float(tau95_val),
                "id_distribution": compute_distribution_stats(id_scores),
                "ood_distribution": compute_distribution_stats(ood_scores),
            }

        group_eval_results[group_key] = {
            "title": group_title,
            "sample_count": len(subset_ood),
            "methods": group_methods_res,
        }

    # 4. Kategori Bazlı Detaylı Analiz (Dinamik - CSV'deki tüm kategoriler)
    categories_eval = {}
    ood_by_cat = defaultdict(list)
    for r in ood_results:
        ood_by_cat[r["true_label"]].append(r)

    for cat_name, cat_records in sorted(ood_by_cat.items()):
        cat_ood_type = cat_records[0]["ood_type"]
        y_true_cat = [1] * len(id_results) + [0] * len(cat_records)

        # En sık tahmin edilen ilk 3 25-sınıf etiketi
        pred_counter = defaultdict(int)
        for r in cat_records:
            pred_counter[r["predicted_class"]] += 1
        sorted_preds = sorted(pred_counter.items(), key=lambda x: x[1], reverse=True)
        top_confusions = [
            {"class": c, "count": cnt, "pct": round((cnt / len(cat_records)) * 100.0, 1)}
            for c, cnt in sorted_preds[:3]
        ]

        cat_method_res = {}
        for m in methods:
            s_key = m["score_key"]
            id_scores = [r[s_key] for r in id_results]
            c_scores = [r[s_key] for r in cat_records]
            all_scores = id_scores + c_scores

            auroc_val = compute_auroc(y_true_cat, all_scores)
            fpr95_val, tau95_val = compute_fpr95(id_scores, c_scores)

            cat_method_res[m["id"]] = {
                "auroc_pct": round(auroc_val * 100.0, 2),
                "fpr95_pct": round(fpr95_val * 100.0, 2),
                "threshold_at_95tpr": float(tau95_val),
                "distribution": compute_distribution_stats(c_scores),
            }

        categories_eval[cat_name] = {
            "ood_type": cat_ood_type,
            "sample_count": len(cat_records),
            "top_predicted_25classes": top_confusions,
            "methods": cat_method_res,
        }

    # 5. Önceki 300 Örnekli Ön Değerlendirme ile Metodolojik Karşılaştırma
    baseline_300 = load_previous_baseline_summary(BASELINE_300_EVALUATION_JSON)

    # 6. Predictions CSV Kaydı (Ayrı 600-örnekli dosya)
    all_combined = id_results + ood_results
    with open(PREDICTIONS_CSV, mode="w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "original_index", "split_type", "ood_type", "true_label",
            "predicted_class", "predicted_correct", "msp",
            "raw_entropy", "negative_entropy", "energy_score",
            "sha256", "image_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_combined:
            writer.writerow({
                "original_index": r["original_index"],
                "split_type": r["split_type"],
                "ood_type": r["ood_type"],
                "true_label": r["true_label"],
                "predicted_class": r["predicted_class"],
                "predicted_correct": 1 if r["predicted_correct"] else 0,
                "msp": f"{r['msp']:.6f}",
                "raw_entropy": f"{r['raw_entropy']:.6f}",
                "negative_entropy": f"{r['negative_entropy']:.6f}",
                "energy_score": f"{r['energy_score']:.6f}",
                "sha256": r["sha256"],
                "image_path": r["image_path"] or "",
            })

    # 7. JSON Raporu Kaydı (Ayrı 600-örnekli dosya)
    report_dict = {
        "evaluation_title": "NutriAI 25 Sınıflı Model Kapsamlı OOD Skor Karşılaştırmalı Değerlendirme Raporu (600 Örnek)",
        "evaluation_context": (
            f"Bu değerlendirme, 10 kategori ({len(far_cats)} Uzak-OOD, {len(near_cats)} Yakın-OOD) "
            f"ve toplam {len(ood_results)} doğrulanmış yerel PNG görseli üzerinde gerçekleştirilmiştir. "
            f"Eski 300 fotoğraflık ön değerlendirme ile metodolojik karşılaştırma sunulur; "
            f"fakat aşırı iyimser (optimistic) bias yaratmamak adına henüz kalıcı bir OOD karar eşiği "
            f"seçilmemiştir ve nihai genelleme iddiasında bulunulmamaktadır."
        ),
        "target_model": {
            "checkpoint_path": str(MODEL_PATH),
            "device_used": str(device),
            "classes_count": len(class_names),
            "id_validation_accuracy_pct": round(id_accuracy, 2),
            "id_eval_sample_count": id_total,
        },
        "ood_dataset_summary": {
            "total_ood_samples": len(ood_results),
            "far_ood_samples": len(far_ood),
            "near_ood_samples": len(near_ood),
            "category_count": len(categories_eval),
            "categories": sorted(list(categories_eval.keys())),
            "far_ood_categories": far_cats,
            "near_ood_categories": near_cats,
        },
        "methods_evaluated": methods,
        "group_evaluation_metrics": group_eval_results,
        "per_category_analysis": categories_eval,
        "comparison_with_preliminary_300": {
            "preliminary_baseline_file": BASELINE_300_EVALUATION_JSON.name,
            "preliminary_baseline_available": baseline_300 is not None,
            "methodology_disclaimer": (
                "Önceki %89,80 AUROC sonucu 300 fotoğraflık (5 kategori) ön değerlendirmeye aittir. "
                "Yeni 600 fotoğraflık sonuçlar daha geniş kapsamlı bir dağılım testi sunar. "
                "Metodolojik olarak karşılaştırılabilir ancak henüz nihai dış genelleme iddiasında "
                "bulunulmamalıdır."
            ),
            "baseline_summary": baseline_300,
        },
        "methodology_notes": {
            "positive_class": "ID (In-Distribution) = 1, OOD (Out-of-Distribution) = 0",
            "score_orientation": "Tüm skorlar yüksek değer = ID kabulü yönünde düzenlenmiştir.",
            "auroc_algorithm": "Mann-Whitney U Test (midpoint tie-breaking)",
            "fpr95_definition": "%95 ID kabul oranı (TPR >= 0.95) eşiğindeki yanlış OOD kabul oranı (FPR).",
            "hard_threshold_policy": "Aşırı iyimser (optimistic) bias yaratmamak adına henüz kalıcı eşik seçilmemiştir.",
            "data_security": {
                "zero_leakage_with_train_25": True,
                "zero_leakage_with_eval_25": True,
                "test_split_untouched": True,
                "sha256_bit_exact_verified": True,
            },
        },
    }

    with open(EVALUATION_JSON, mode="w", encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    # 8. Konsol Özet Tablosu
    _print_console_summary(
        id_accuracy=id_accuracy,
        id_correct=id_correct,
        id_total=id_total,
        ood_total=len(ood_results),
        far_count=len(far_ood),
        near_count=len(near_ood),
        far_cats=far_cats,
        near_cats=near_cats,
        group_eval_results=group_eval_results,
        categories_eval=categories_eval,
        methods=methods,
        baseline_300=baseline_300,
        device=device,
    )


def _print_console_summary(
    id_accuracy: float,
    id_correct: int,
    id_total: int,
    ood_total: int,
    far_count: int,
    near_count: int,
    far_cats: list[str],
    near_cats: list[str],
    group_eval_results: dict,
    categories_eval: dict,
    methods: list[dict],
    baseline_300: dict | None,
    device: torch.device,
) -> None:
    """Sonuçları konsola estetik, dinamik ve net bir tablo formatında sunar."""
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — 25 Sınıflı Model Kapsamlı OOD Değerlendirme Raporu (600 Örnek)")
    print(DOUBLE_LINE)
    print(f"  Model             : MobileNetV3-Small (25 Sınıf, TurkishFoods-25)")
    print(f"  Hesaplama Cihazı  : {device}")
    print(f"  ID Doğrulama Seti : {id_total:,} görsel ('ml/data/clean_eval_25.csv')")
    print(f"  OOD Test Seti     : {ood_total:,} görsel ('ml/data/ood_eval_25.csv', {len(categories_eval)} Kategori)")
    print(f"    • Uzak-OOD (Far): {far_count:,} ({', '.join(far_cats)})")
    print(f"    • Yakın-OOD(Near): {near_count:,} ({', '.join(near_cats)})")

    print(f"\n{LINE}")
    print("  📢 METODOLOJİK BİLGİLENDİRME VE GÜVENLİK İLKELERİ:")
    print("     1. Eski %89,80 AUROC sonucu 300 fotoğraflık (5 kategori) ön değerlendirmeye aittir.")
    print("     2. Yeni 600 fotoğraflık (10 kategori) sonuçlar metodolojik olarak karşılaştırılabilir;")
    print("        ancak henüz nihai dış genelleme (generalization) iddiasında bulunulmamalıdır.")
    print("     3. Geliştirme aşamasında aşırı iyimser (optimistic bias) sonuçlara yol açmamak")
    print("        amacıyla henüz kalıcı bir OOD reddetme karar eşiği SEÇİLMEMİŞTİR.")
    print("     4. Tüm metriklerde yüksek skor = ID kabulünü temsil eder.")
    print(LINE)

    # 1. ID Doğruluk Kontrolü
    print(f"\n{LINE}")
    print(f"  1) Modelin ID Doğrulama Performansı (TurkishFoods-25 'eval')")
    print(LINE)
    print(f"    • Doğruluk (Accuracy) : %{id_accuracy:.2f} ({id_correct}/{id_total} doğru tahmin)")

    # 2. Skor Yöntemleri ve Grup Bazlı AUROC & FPR@95% TPR Tablosu (Dinamik)
    print(f"\n{LINE}")
    print("  2) Skor Yöntemlerinin OOD Tespiti Performansı (AUROC ve FPR@95% TPR)")
    print(LINE)
    header_fmt = "  {:<32} | {:<22} | {:<12} | {:<16}"
    row_fmt    = "  {:<32} | {:<22} | %{:<10.2f} | %{:<14.2f}"
    print(header_fmt.format("Skor Yöntemi", "OOD Değerlendirme Kümesi", "AUROC ↑", "FPR@95% TPR ↓"))
    print("  " + "─" * 88)

    group_keys = [
        ("all_ood", f"Tüm OOD ({ood_total:,} örnek)"),
        ("far_ood", f"Uzak-OOD ({far_count:,} örnek)"),
        ("near_ood", f"Yakın-OOD ({near_count:,} örnek)"),
    ]

    for m in methods:
        m_id = m["id"]
        m_name = m["name"]
        for g_key, g_label in group_keys:
            if g_key in group_eval_results:
                m_res = group_eval_results[g_key]["methods"][m_id]
                print(row_fmt.format(m_name[:32], g_label, m_res["auroc_pct"], m_res["fpr95_pct"]))
        print("  " + "┄" * 88)

    # 3. Önceki 300 Örnekli Ön Değerlendirme ile Karşılaştırma Tablosu
    if baseline_300 and "groups" in baseline_300:
        print(f"\n{LINE}")
        print("  3) Metodolojik Karşılaştırma: Eski (300 Örnek, 5 Kat.) vs Yeni (600 Örnek, 10 Kat.)")
        print(LINE)
        cmp_hdr = "  {:<26} | {:<14} | {:<14} | {:<14} | {:<14}"
        cmp_row = "  {:<26} | %{:<12.2f} | %{:<12.2f} | %{:<12.2f} | %{:<12.2f}"
        print(cmp_hdr.format("Küme / Skor", "Eski AUROC", "Yeni AUROC", "Eski FPR95", "Yeni FPR95"))
        print("  " + "─" * 88)

        score_labels = [
            ("msp", "MSP"),
            ("negative_entropy", "Negatif Entropi"),
            ("energy_score", "LogSumExp Enerji"),
        ]

        for g_key, g_title in [("all_ood", "Tüm OOD"), ("far_ood", "Uzak-OOD"), ("near_ood", "Yakın-OOD")]:
            if g_key in group_eval_results and g_key in baseline_300["groups"]:
                for s_id, s_name in score_labels:
                    old_m = baseline_300["groups"][g_key]["methods"].get(s_id, {})
                    new_m = group_eval_results[g_key]["methods"].get(s_id, {})
                    old_auc = old_m.get("auroc_pct", 0.0)
                    new_auc = new_m.get("auroc_pct", 0.0)
                    old_fpr = old_m.get("fpr95_pct", 0.0)
                    new_fpr = new_m.get("fpr95_pct", 0.0)
                    tag = f"{g_title} - {s_name}"
                    print(cmp_row.format(tag[:26], old_auc, new_auc, old_fpr, new_fpr))
                print("  " + "┄" * 88)

    # 4. Kategori Bazlı Detay Dağılımı ve Yanlış Tahmin Eğilimleri (10 Kategori)
    print(f"\n{LINE}")
    print("  4) Kategori Bazlı Metrikler ve Modelin En Sık Yanıldığı 25-Sınıf Tahminleri")
    print(LINE)
    cat_header = "  {:<20} | {:<10} | {:<6} | {:<10} | {:<10} | {:<10} | {:<20}"
    cat_row    = "  {:<20} | {:<10} | {:<6} | %{:<8.2f} | %{:<8.2f} | %{:<8.2f} | {:<20}"
    print(cat_header.format("Kategori", "Tür", "Örnek", "MSP AUROC", "Ent. AUROC", "Enj. AUROC", "En Sık Tahmin"))
    print("  " + "─" * 98)

    for cat_name, cat_data in categories_eval.items():
        ood_type_str = "Uzak" if cat_data["ood_type"] == "far_ood" else "Yakın"
        cnt = cat_data["sample_count"]
        msp_auc = cat_data["methods"]["msp"]["auroc_pct"]
        ent_auc = cat_data["methods"]["negative_entropy"]["auroc_pct"]
        enj_auc = cat_data["methods"]["energy_score"]["auroc_pct"]

        top_pred = cat_data["top_predicted_25classes"][0] if cat_data["top_predicted_25classes"] else {"class": "-", "pct": 0}
        top_str = f"{top_pred['class']} (%{top_pred['pct']:.0f})"

        print(cat_row.format(cat_name, ood_type_str, cnt, msp_auc, ent_auc, enj_auc, top_str[:20]))

    print(f"\n{LINE}")
    print("  💾 ÇIKTI DOSYALARI:")
    print(f"     • Yeni Detaylı Skorlar CSV   : {PREDICTIONS_CSV}")
    print(f"     • Yeni Değerlendirme JSON    : {EVALUATION_JSON}")
    print(f"     • Korunan Eski Baseline JSON : {BASELINE_300_EVALUATION_JSON}")
    print(f"     • Korunan Eski Baseline CSV  : {BASELINE_300_PREDICTIONS_CSV}")
    print(f"{DOUBLE_LINE}\n")


# ── Ana Fonksiyon ─────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="NutriAI 25 Sınıflı Model İçin 600 Örnekli Kapsamlı OOD Değerlendirme"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Çıkarım batch boyutu (varsayılan: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Hesaplama cihazı ('cuda' veya 'cpu'). Belirtilmezse otomatik seçilir.",
    )
    return parser.parse_args()


def main() -> None:
    start_time = time.time()
    args = parse_args()

    # Cihaz seçimi
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — 25 Sınıflı Model 600 Örnekli Kapsamlı OOD Değerlendirme Süreci")
    print(DOUBLE_LINE)
    print(f"  Cihaz: {device}")
    print(f"  Batch Boyutu: {args.batch_size}")

    # 1. 25 Sınıflı Modeli Yükle
    print(f"\n{LINE}")
    print("  1) Model Checkpoint Yüklenmesi")
    print(LINE)
    model, class_names, checkpoint = load_trained_model(MODEL_PATH, device)
    print(f"  ✓ Checkpoint yüklendi: {MODEL_PATH.name}")
    print(f"  ✓ Model mimarisi: MobileNetV3-Small ({len(class_names)} sınıf)")

    # 2. ID ve OOD CSV Listelerini Oku ve Doğrula
    print(f"\n{LINE}")
    print("  2) ID ve OOD Veri Listelerinin Okunması ve Bütünlük Doğrulaması")
    print(LINE)
    id_records = load_id_records(ID_EVAL_CSV)
    print(f"  ✓ ID değerlendirme listesi yüklendi: {len(id_records):,} örnek ({ID_EVAL_CSV.name})")

    ood_records = load_and_verify_ood_records(OOD_EVAL_CSV, DATA_DIR)
    print(f"  ✓ OOD değerlendirme listesi yüklendi: {len(ood_records):,} örnek ({OOD_EVAL_CSV.name})")
    print(f"  ✓ Tüm {len(ood_records)} OOD PNG dosyasının varlığı ve SHA-256 bütünlüğü diskten birebir doğrulandı.")

    # 3. Çapraz Sızıntı (Leakage) Denetimi
    print(f"\n{LINE}")
    print("  3) Sıfır Sızıntı (Zero-Leakage) ve Ayrıklık Denetimi")
    print(LINE)
    verify_cross_dataset_leakage(ood_records, id_records, ID_TRAIN_CSV)
    print("  ✓ OOD listesi ile 25 sınıflı doğrulama (eval) arasında 0 ortak SHA-256 (çakışma yok).")
    print("  ✓ OOD listesi ile 25 sınıflı eğitim (train) arasında 0 ortak SHA-256 (sızıntı yok).")

    # 4. TurkishFoods-25 Hugging Face 'eval' Bölümünü Yükle (test HARİÇ)
    print(f"\n{LINE}")
    print("  4) TurkishFoods-25 'eval' Bölümünün Yüklenmesi (test ASLA açılmaz)")
    print(LINE)
    try:
        hf_eval = load_dataset(
            DATASET_NAME,
            split="eval",
            cache_dir=str(CACHE_DIR),
        ).cast_column("image", DatasetImage(decode=False))
        print(f"  ✓ {DATASET_NAME} 'eval' bölümü yüklendi ({len(hf_eval):,} örnek).")
    except Exception as exc:
        print(f"❌ Veri seti önbellekten yüklenemedi: {exc}")
        sys.exit(1)

    verify_id_eval_hf_dataset(id_records, hf_eval, class_names)
    print("  ✓ ID değerlendirme kayıtları ile Hugging Face 'eval' bölümü birebir örtüşüyor.")

    # 5. Dönüşümler ve DataLoader Hazırlığı
    eval_transform = transforms.Compose([
        transforms.Resize(CROP_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    id_dataset = TurkishFoods25EvalDataset(
        hf_dataset=hf_eval,
        records=id_records,
        transform=eval_transform,
    )
    ood_dataset = LocalOODEvalDataset(
        records=ood_records,
        base_data_dir=DATA_DIR,
        transform=eval_transform,
    )

    id_loader = DataLoader(
        id_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    ood_loader = DataLoader(
        ood_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # 6. Çıkarım ve Skor Hesaplama
    print(f"\n{LINE}")
    print("  5) Model Çıkarımı ve Skor Hesaplaması (MSP, Entropi, LogSumExp Enerji)")
    print(LINE)
    print("  ⚡ ID örnekleri üzerinden model çıkarımı yapılıyor...")
    id_results = run_inference_on_loader(
        model=model,
        loader=id_loader,
        records=id_records,
        class_names=class_names,
        device=device,
    )
    print(f"  ✓ {len(id_results):,} ID örneği tamamlandı.")

    print("  ⚡ OOD yerel PNG örnekleri üzerinden model çıkarımı yapılıyor...")
    ood_results = run_inference_on_loader(
        model=model,
        loader=ood_loader,
        records=ood_records,
        class_names=class_names,
        device=device,
    )
    print(f"  ✓ {len(ood_results):,} OOD örneği tamamlandı.")

    # 7. Raporlama ve Dosya Kaydı
    print(f"\n{LINE}")
    print("  6) AUROC, FPR@95% TPR Analizi ve Dosya Çıktıları")
    print(LINE)
    evaluate_and_export_ood(
        id_results=id_results,
        ood_results=ood_results,
        class_names=class_names,
        checkpoint_info=checkpoint,
        device=device,
    )

    elapsed = time.time() - start_time
    print(f"  Toplam değerlendirme süresi: {elapsed:.1f} saniye.\n")


if __name__ == "__main__":
    main()
