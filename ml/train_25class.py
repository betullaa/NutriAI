#!/usr/bin/env python3
"""
NutriAI — 25 Sınıflı MobileNetV3-Small Model Eğitim Scripti
===========================================================
Bu script, NutriAI yemek tanıma sistemini 15 sınıftan TurkishFoods-25 veri setindeki
25 sınıfın tamamına genişletmek üzere MobileNetV3-Small mimarisini transfer learning
yöntemiyle eğitir.

Hedef 25 Kategori (Sabit Alfabetik İndeks Sırası):
   0: asure,           1: baklava,        2: biber_dolmasi,  3: borek,
   4: cig_kofte,       5: enginar,        6: et_sote,        7: gozleme,
   8: hamsi,           9: hunkar_begendi, 10: icli_kofte,   11: ispanak,
  12: izmir_kofte,    13: karniyarik,     14: kebap,        15: kisir,
  16: kuru_fasulye,   17: lahmacun,       18: lokum,        19: manti,
  20: mucver,         21: pirinc_pilavi,  22: simit,        23: taze_fasulye,
  24: yaprak_sarma

Temel Mimari ve Eğitim Kararları:
  1. Veri Kaynağı: 'ml/data/clean_train_25.csv' (8.507 eğitim) ve
     'ml/data/clean_eval_25.csv' (1.145 doğrulama) temiz listeleri kullanılır.
  2. Hugging Face Önbelleği: Yalnızca yunusserhat/TurkishFoods-25 veri setinin
     'train' ve 'eval' bölümleri açık split parametresiyle okunur; 'test' bölümüne
     kesinlikle dokunulmaz.
  3. Veri Bütünlüğü ve Güvenliği:
     - CSV dosyalarındaki 'original_index', 'label' ve 'sha256' değerleri doğrulanır.
     - TurkishFoods-25 örneklerinin etiketleri ve SHA-256 hash'leri eşleştirilir.
     - Yeni eğitim ve yeni doğrulama kümeleri arasında sıfır SHA-256 çakışması
       (veri sızıntısı / leakage denetimi) doğrulanır.
  4. Donanım & Batch Size (RTX 4060 Laptop 8 GB VRAM):
     MobileNetV3-Small (~2.5M parametre) ve 224x224 çözünürlük için varsayılan olarak
     BATCH_SIZE=64 seçilmiştir (~1.5-2.0 GB VRAM).
     ÖNEMLİ UYARI: GPU bellek kullanımı işletim sistemi, arka plan görsel süreçleri veya
     farklı donanımlara göre değişkenlik gösterebilir ve garanti edilemez. Bellek
     yetersizliğinde (CUDA Out of Memory - OOM) batch size 32 veya 16'ya düşürülebilir.
  5. Sınıf Dengesizliği Yaklaşımı (Class Weighting):
     Ters sınıf frekansı ağırlıklı CrossEntropyLoss (balanced class weighting)
     kullanılır: w_c = N_total / (25 * N_c).
     - Az temsil edilen kategorilerin kayıp fonksiyonundaki ağırlığı artırılır.
     - Veri kopyalama (oversampling) yapılmadığı için aşırı ezber (overfitting)
       riski azalır ve epoch süreleri deterministik kalır.
  6. En İyi Model Seçim Kriteri (Macro-F1):
     Model seçimi doğrulama 'macro-F1' skoruna göre yapılır (tüm 25 sınıfa eşit
     önem verilir). Ayrıca accuracy ve val_loss değerleri de kaydedilir.
  7. Erken Durdurma (Early Stopping):
     Maksimum 15 epoch çalışır; val macro-F1 skoru 3 epoch (patience=3) boyunca
     iyileşmezse eğitim otomatik olarak sonlandırılır.
  8. Çıktılar:
     - Checkpoint   : 'ml/models/mobilenetv3_small_25class.pt'
     - Eğitim Özeti : 'ml/outputs/train_25class_history.csv'
     - Metrikler    : 'ml/outputs/train_25class_metrics.json'
     - Karmaşıklık  : 'ml/outputs/train_25class_confusion.csv'

Önemli Metodolojik Sınırlar:
  - Bu sonuçlar yalnızca geliştirme doğrulama kümesi üzerinde ölçülmektedir;
    bağımsız bir dış test kümesi performansı anlamına gelmez.
  - Model kapalı uçlu (closed-set) 25 sınıflı bir sınıflandırıcıdır; 25 sınıf
    dışındaki yemekleri otomatik olarak reddettiği varsayılmamalıdır.
    OOD tespiti sonraki aşamalarda ayrıca ele alınmalıdır.
"""

from collections import defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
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
MODEL_DIR = Path(__file__).resolve().parent / "models"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# Temiz 25 Sınıflı Veri Listeleri
TRAIN_CSV = DATA_DIR / "clean_train_25.csv"
EVAL_CSV = DATA_DIR / "clean_eval_25.csv"

# 25 Sınıflı Model ve Rapor Çıktıları (15 sınıflı dosyalar korunur, ezilmez)
BEST_MODEL_PATH = MODEL_DIR / "mobilenetv3_small_25class.pt"
HISTORY_CSV_PATH = OUTPUT_DIR / "train_25class_history.csv"
METRICS_JSON_PATH = OUTPUT_DIR / "train_25class_metrics.json"
CONFUSION_CSV_PATH = OUTPUT_DIR / "train_25class_confusion.csv"

# 25 Sınıf Sırası (Sabit, Deterministik Alfabetik Sıralama)
CLASS_NAMES = [
    "asure",
    "baklava",
    "biber_dolmasi",
    "borek",
    "cig_kofte",
    "enginar",
    "et_sote",
    "gozleme",
    "hamsi",
    "hunkar_begendi",
    "icli_kofte",
    "ispanak",
    "izmir_kofte",
    "karniyarik",
    "kebap",
    "kisir",
    "kuru_fasulye",
    "lahmacun",
    "lokum",
    "manti",
    "mucver",
    "pirinc_pilavi",
    "simit",
    "taze_fasulye",
    "yaprak_sarma",
]
NUM_CLASSES = len(CLASS_NAMES)
LABEL_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_LABEL = {i: name for i, name in enumerate(CLASS_NAMES)}

# Eğitim Hiperparametreleri
SEED = 42
IMAGE_SIZE = 224
CROP_SIZE = 256
# BATCH_SIZE: RTX 4060 Laptop (8 GB VRAM) için varsayılan olarak 64 seçilmiştir.
# DİKKAT: GPU bellek kullanımı arka plan süreçlerine ve GPU mimarisine göre
# kesin olarak garanti edilemez. Bellek yetersizliği (CUDA OOM) durumunda
# BATCH_SIZE değeri 32 veya 16'ya düşürülebilir.
BATCH_SIZE = 64
LEARNING_RATE = 3e-4   # Transfer learning için kararlı başlangıç öğrenme oranı
WEIGHT_DECAY = 1e-2    # Ağırlık regülarizasyonu (AdamW)
MAX_EPOCHS = 15        # Maksimum epoch sayısı
PATIENCE = 3           # Doğrulama macro-F1 iyileşmesi için erken durdurma sabrı
NUM_WORKERS = 0        # Windows ortamında güvenli ve deterministik DataLoader için 0

LINE = "─" * 72
DOUBLE_LINE = "═" * 72


# ── Rastgelelik Tohumu (Reproducibility) ───────────────────────────────────────


def set_seed(seed: int = SEED) -> None:
    """Tekrarlanabilir sonuçlar için tüm rastgelelik tohumlarını sabitler."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── CSV Doğrulama ve Yükleme ──────────────────────────────────────────────────


def load_and_validate_csv(csv_path: Path, split_name: str) -> list[dict]:
    """
    CSV dosyasının varlığını, gerekli sütunlarını ve geçerliliğini denetler.
    Beklenen sütunlar: original_index, label, sha256
    """
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"❌ HATA: '{split_name}' için beklenen CSV dosyası bulunamadı:\n"
            f"  -> {csv_path}\n"
            f"Lütfen önce 'ml/prepare_25class_dataset.py' çalıştırılarak temiz listelerin üretildiğinden emin olun."
        )

    records = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"original_index", "label", "sha256"}
        fieldnames = set(reader.fieldnames or [])

        if not required_cols.issubset(fieldnames):
            missing = required_cols - fieldnames
            raise ValueError(
                f"❌ HATA: {csv_path.name} dosyasında gerekli sütunlar eksik: {missing}"
            )

        for row_num, row in enumerate(reader, start=2):
            idx_str = (row.get("original_index") or "").strip()
            label = (row.get("label") or "").strip()
            sha = (row.get("sha256") or "").strip().lower()

            if not idx_str or not label or not sha:
                raise ValueError(
                    f"❌ HATA: {csv_path.name} satır {row_num}: Boş veya eksik alan tespit edildi: {row}"
                )

            try:
                orig_idx = int(idx_str)
                if orig_idx < 0:
                    raise ValueError("Negatif indeks olamaz.")
            except ValueError:
                raise ValueError(
                    f"❌ HATA: {csv_path.name} satır {row_num}: 'original_index' geçerli pozitif tamsayı olmalıdır: '{idx_str}'"
                )

            if label not in LABEL_TO_IDX:
                raise ValueError(
                    f"❌ HATA: {csv_path.name} satır {row_num}: Tanımsız etiket '{label}'. "
                    f"Beklenen 25 sınıf: {CLASS_NAMES}"
                )

            if len(sha) != 64 or not all(c in "0123456789abcdef" for c in sha):
                raise ValueError(
                    f"❌ HATA: {csv_path.name} satır {row_num}: Geçersiz SHA-256 hash değeri: '{sha}'"
                )

            records.append({
                "original_index": orig_idx,
                "label": label,
                "sha256": sha,
            })

    if not records:
        raise ValueError(f"❌ HATA: {csv_path.name} dosyası boş!")

    return records


def verify_no_data_leakage(train_records: list[dict], eval_records: list[dict]) -> None:
    """Eğitim ve doğrulama CSV'leri arasında ortak SHA-256 olmadığını doğrular."""
    train_hashes = {r["sha256"] for r in train_records}
    eval_hashes = {r["sha256"] for r in eval_records}
    common = train_hashes & eval_hashes

    if common:
        raise ValueError(
            f"❌ KRİTİK VERİ SIZINTISI (LEAKAGE): Eğitim ve doğrulama listeleri arasında "
            f"{len(common)} adet ortak görsel (SHA-256) tespit edildi!\n"
            f"Eğitim başlatılamaz."
        )


def _image_hash(img: Image.Image) -> str | None:
    """Görselin ham piksel verisinden RGB PNG normalizasyonlu SHA-256 özeti üretir."""
    try:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return hashlib.sha256(buf.getvalue()).hexdigest()
    except Exception:
        return None


def verify_hf_split_classes(
    hf_train,
    hf_eval,
    expected_class_names: list[str],
) -> list[str]:
    """
    Hugging Face 'train' ve 'eval' bölümlerindeki sınıf adı tanımlarını doğrular:
      1) Her iki bölümde de 'label' özelliği ve .names listesi bulunmalıdır.
      2) 'train' ve 'eval' bölümlerinin sınıf isimleri ve sıraları birebir aynı olmalıdır.
      3) Tanımlı 25 sınıf kümesi ile beklenen sınıflar kümesi tam olarak örtüşmelidir.
    Herhangi bir uyuşmazlıkta açıklayıcı ValueError ile programı durdurur.
    """
    for split_name, ds in [("train", hf_train), ("eval", hf_eval)]:
        if not hasattr(ds, "features") or "label" not in ds.features:
            raise ValueError(
                f"❌ HATA: '{split_name}' bölümünde 'label' özelliği bulunamadı!"
            )
        feat = ds.features["label"]
        if not hasattr(feat, "names") or not feat.names:
            raise ValueError(
                f"❌ HATA: '{split_name}' bölümündeki 'label' özelliğinde sınıf adları (.names) tanımlı değil!"
            )

    train_names = list(hf_train.features["label"].names)
    eval_names = list(hf_eval.features["label"].names)

    if train_names != eval_names:
        raise ValueError(
            f"❌ BÖLÜMLER ARASI SINIF SIRASI UYUŞMAZLIĞI:\n"
            f"   'train' ve 'eval' bölümlerinin sınıf isimleri veya sıraları farklı!\n"
            f"   train: {train_names}\n"
            f"   eval : {eval_names}"
        )

    expected_set = set(expected_class_names)
    actual_set = set(train_names)
    if actual_set != expected_set:
        missing = expected_set - actual_set
        unexpected = actual_set - expected_set
        raise ValueError(
            f"❌ SINIF KÜMESİ UYUŞMAZLIĞI: Hugging Face sınıfları beklenen 25 sınıfla uyuşmuyor!\n"
            f"   Eksik sınıflar: {sorted(missing)}\n"
            f"   Beklenmeyen sınıflar: {sorted(unexpected)}"
        )

    return train_names


def verify_records_match_hf_dataset(
    hf_dataset,
    records: list[dict],
    split_name: str,
    label_names: list[str] | None,
    expected_count: int | None = None,
) -> None:
    """
    CSV kayıtlarındaki tüm görseller için veri bütünlüğünü doğrular:
      1) Beklenen örnek sayısı (örn. train için 8.507, eval için 1.145) doğrulanır.
      2) Tüm original_index'lerin Hugging Face veri seti sınırları içinde olduğu kontrol edilir.
      3) Her kaydın 'label' değerinin Hugging Face örneğindeki etiketle birebir eşleştiği doğrulanır.
      4) Örneklem yerine CSV'DEKİ TÜM KAYITLARIN (train 8.507, eval 1.145) SHA-256 hash'i
         görsel ham piksel verisinden RGB PNG normalizasyonuyla hesaplanarak doğrulanır.
    Herhangi bir uyuşmazlıkta açıklayıcı hata verilerek eğitim başlatılmadan durdurulur.
    """
    dataset_len = len(hf_dataset)

    # 1. Beklenen kayıt sayısı kontrolü
    if expected_count is not None and len(records) != expected_count:
        raise ValueError(
            f"❌ KAYIT SAYISI UYUŞMAZLIĞI: '{split_name}' listesinde beklenen {expected_count:,} "
            f"örnek yerine {len(records):,} örnek bulundu!"
        )

    # 2. Sınır kontrolü
    out_of_bounds = [
        r["original_index"]
        for r in records
        if r["original_index"] < 0 or r["original_index"] >= dataset_len
    ]
    if out_of_bounds:
        raise IndexError(
            f"❌ HATA: '{split_name}' CSV dosyasındaki {len(out_of_bounds)} adet indeks "
            f"veri seti sınırları dışındadır! (Veri seti boyutu: {dataset_len:,}, "
            f"Hatalı ilk indeksler: {out_of_bounds[:5]})"
        )

    print(
        f"    🔍 '{split_name}' bölümü tam doğrulanıyor ({len(records):,} örnek; "
        f"original_index, label ve SHA-256)..."
    )

    # 3. Her kayıt için indeks, etiket ve SHA-256 tam doğrulaması (örneklem değil, tamamı)
    for idx, r in enumerate(records):
        orig_idx = r["original_index"]
        expected_label = r["label"]
        expected_sha = r["sha256"]

        ex = hf_dataset[orig_idx]

        # Etiket doğrulaması
        raw_label = ex.get("label")
        if label_names is not None and isinstance(raw_label, int):
            actual_label = label_names[raw_label]
        else:
            actual_label = str(raw_label)

        if actual_label != expected_label:
            raise ValueError(
                f"❌ ETİKET UYUŞMAZLIĞI: '{split_name}' bölümünde sıra {idx+1}/{len(records)} "
                f"(original_index={orig_idx}) için CSV etiketi '{expected_label}' iken "
                f"Hugging Face etiketi '{actual_label}'!"
            )

        # SHA-256 hash doğrulaması (tüm görseller için)
        img = _safe_load_pil(ex)
        try:
            actual_sha = _image_hash(img)
        finally:
            if hasattr(img, "close") and callable(img.close):
                img.close()

        if actual_sha is None:
            raise ValueError(
                f"❌ BOZUK GÖRSEL / HASH ÜRETİLEMEDİ: '{split_name}' bölümünde "
                f"original_index={orig_idx} görselinden SHA-256 üretilemedi!"
            )

        if actual_sha != expected_sha:
            raise ValueError(
                f"❌ SHA-256 UYUŞMAZLIĞI: '{split_name}' bölümünde sıra {idx+1}/{len(records)} "
                f"(original_index={orig_idx}, etiket='{expected_label}') için beklenen hash "
                f"'{expected_sha}' iken görselden hesaplanan '{actual_sha}'!"
            )

        if (idx + 1) % 1000 == 0 or (idx + 1) == len(records):
            print(f"       … {idx + 1:,}/{len(records):,} görsel başarıyla doğrulandı")

    print(
        f"    ✓ '{split_name}' bölümündeki {len(records):,} görselin tamamında "
        f"original_index, label ve SHA-256 birebir doğrulandı."
    )


# ── Görsel Okuma ve PyTorch Dataset ───────────────────────────────────────────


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


class TurkishFood25Dataset(Dataset):
    """25 sınıflı eğitim ve doğrulama için PyTorch Dataset sınıfı."""

    def __init__(
        self,
        hf_dataset,
        records: list[dict],
        label_to_idx: dict[str, int],
        transform=None,
    ):
        self.hf_dataset = hf_dataset
        self.records = records
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        orig_idx = rec["original_index"]
        label_str = rec["label"]
        target = self.label_to_idx[label_str]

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

        return tensor_img, target


# ── Veri Dönüşümleri (Augmentation & ImageNet Normalizasyonu) ─────────────────


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """
    Eğitim için veri artırma (crop, flip, rotation, jitter) ve doğrulama için
    deterministik ImageNet normalizasyonu tanımlar.
    """
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(CROP_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, eval_transform


# ── Sınıf Dengesizliği Yaklaşımı (Class Weighting) ─────────────────────────────


def compute_class_weights(
    records: list[dict],
    label_to_idx: dict[str, int],
    num_classes: int,
) -> tuple[torch.Tensor, dict[str, int]]:
    """
    Kategori dengesizliğini dengelemek için ters sınıf frekansı hesaplar:
      w_c = total_samples / (num_classes * count_c)

    Rasyonel:
      - 25 sınıf arasında örnek sayısı az olan yemeklerin cezasını artırarak
        modelin azınlık sınıfları ihmal etmesini önler.
      - Oversampling yapmadığı için eğitim süresini uzatmaz ve ezber riskini düşürür.
    """
    counts = [0] * num_classes
    for r in records:
        counts[label_to_idx[r["label"]]] += 1

    total = len(records)
    weights = [
        total / (num_classes * counts[i]) if counts[i] > 0 else 1.0
        for i in range(num_classes)
    ]

    count_dict = {IDX_TO_LABEL[i]: counts[i] for i in range(num_classes)}
    return torch.tensor(weights, dtype=torch.float32), count_dict


# ── Model Mimarisi (MobileNetV3-Small Fine-Tuning) ─────────────────────────────


def create_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    """
    ImageNet ile önceden eğitilmiş MobileNetV3-Small modelini yükler ve
    son sınıflandırma katmanını 25 kategoriye uyarlar.
    Tüm ağ parametreleri fine-tuning için eğitilebilir durumdadır.
    """
    try:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
    except AttributeError:
        model = models.mobilenet_v3_small(pretrained=True)

    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)

    return model


# ── Değerlendirme ve Detaylı Metrik Hesaplama ──────────────────────────────────


def compute_metrics(
    all_preds: list[int],
    all_targets: list[int],
    num_classes: int,
    class_names: list[str],
) -> dict:
    """Doğruluk, kategori bazlı Precision/Recall/F1 ve Confusion Matrix hesaplar."""
    cm = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(all_targets, all_preds):
        cm[t][p] += 1

    total_samples = len(all_targets)
    correct = sum(cm[i][i] for i in range(num_classes))
    accuracy = correct / total_samples if total_samples > 0 else 0.0

    per_class = {}
    precisions = []
    recalls = []
    f1s = []

    for c in range(num_classes):
        tp = cm[c][c]
        fp = sum(cm[i][c] for i in range(num_classes) if i != c)
        fn = sum(cm[c][j] for j in range(num_classes) if j != c)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

        per_class[class_names[c]] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "support": int(tp + fn),
        }

    macro_precision = sum(precisions) / num_classes
    macro_recall = sum(recalls) / num_classes
    macro_f1 = sum(f1s) / num_classes

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def print_metrics_table(metrics: dict, class_names: list[str]) -> None:
    """25 sınıf bazında metrik tablosunu konsola yazdırır."""
    print(f"\n    {'#':<3} {'Kategori':<18} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Destek':>8}")
    print(f"    {'-'*3} {'-'*18} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
    for idx, name in enumerate(class_names, start=1):
        m = metrics["per_class"][name]
        print(
            f"    {idx:<3} {name:<18} "
            f"{m['precision']*100:>9.2f}% "
            f"{m['recall']*100:>9.2f}% "
            f"{m['f1_score']*100:>9.2f}% "
            f"{m['support']:>8d}"
        )
    print(f"    {'-'*3} {'-'*18} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
    tot_support = sum(m['support'] for m in metrics['per_class'].values())
    print(
        f"    {'':<3} {'Macro Ortalama':<18} "
        f"{metrics['macro_precision']*100:>9.2f}% "
        f"{metrics['macro_recall']*100:>9.2f}% "
        f"{metrics['macro_f1']*100:>9.2f}% "
        f"{tot_support:>8d}"
    )


def save_confusion_matrix_csv(filepath: Path, cm: list[list[int]], class_names: list[str]) -> None:
    """Confusion matrix'i CSV dosyası olarak kaydeder."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true_label"] + class_names)
        for i, name in enumerate(class_names):
            writer.writerow([name] + cm[i])


# ── Değerlendirme Döngüsü ─────────────────────────────────────────────────────


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict]:
    """Doğrulama kümesinde ortalama kaybı ve 25 sınıflı metrikleri hesaplar."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    metrics = compute_metrics(all_preds, all_targets, NUM_CLASSES, CLASS_NAMES)
    return avg_loss, metrics


# ── Ana Eğitim Fonksiyonu ─────────────────────────────────────────────────────


def train() -> None:
    set_seed(SEED)

    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — 25 Sınıflı MobileNetV3-Small Model Eğitimi")
    print(DOUBLE_LINE)

    # 1. Cihaz Seçimi
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  Cihaz            : GPU ({device_name} — {vram_gb:.1f} GB VRAM)")
    else:
        print("  Cihaz            : CPU")

    print(f"  Hedef Sınıflar   : {NUM_CLASSES} Kategori")
    print(f"  Görüntü Boyutu   : {IMAGE_SIZE}x{IMAGE_SIZE} (Crop: {CROP_SIZE})")
    print(f"  Batch Size       : {BATCH_SIZE} (RTX 4060 için varsayılan; bellek yetersizliğinde 32 veya 16'ya düşürülebilir)")
    print(f"  Maksimum Epoch   : {MAX_EPOCHS}")
    print(f"  Erken Durdurma   : {PATIENCE} epoch sabır (Doğrulama Macro-F1 kriteri)")
    print(f"  Öğrenme Oranı    : {LEARNING_RATE} (AdamW + CosineAnnealing)")
    print(f"  Rastgelelik Tohumu: {SEED}")

    # 2. CSV Listelerinin Doğrulanması
    print(f"\n{LINE}")
    print("  1) Temiz CSV Listelerinin Doğrulanması (clean_train_25 & clean_eval_25)")
    print(LINE)
    train_records = load_and_validate_csv(TRAIN_CSV, "train")
    eval_records = load_and_validate_csv(EVAL_CSV, "eval")
    verify_no_data_leakage(train_records, eval_records)
    print(f"    ✓ train listesi doğrulandı: {len(train_records):,} örnek (beklenen: 8,507)")
    print(f"    ✓ eval listesi doğrulandı : {len(eval_records):,} örnek (beklenen: 1,145)")
    print("    ✓ Veri sızıntısı (leakage) kontrolü: Sıfır ortak SHA-256 hash'i.")

    # 3. Hugging Face Önbelleğinden Bölümlerin Yüklenmesi
    print(f"\n{LINE}")
    print("  2) Hugging Face Önbelleğinden 'train' ve 'eval' Yüklenmesi ve Bütünlük Doğrulaması")
    print(LINE)
    print(f"    Önbellek konumu: {CACHE_DIR}")

    try:
        hf_train = load_dataset(
            DATASET_NAME,
            split="train",
            cache_dir=str(CACHE_DIR),
        ).cast_column("image", DatasetImage(decode=False))

        hf_eval = load_dataset(
            DATASET_NAME,
            split="eval",
            cache_dir=str(CACHE_DIR),
        ).cast_column("image", DatasetImage(decode=False))
    except Exception as exc:
        print(f"❌ Veri seti önbellekten yüklenemedi: {exc}")
        sys.exit(1)

    print("    ✓ 'train' bölümü yüklendi (test açılmadı).")
    print("    ✓ 'eval' bölümü yüklendi (test açılmadı).")

    # Hugging Face train ve eval bölümlerinin sınıf isimleri ve sıralarının doğrulanması
    hf_label_names = verify_hf_split_classes(hf_train, hf_eval, CLASS_NAMES)
    print(f"    ✓ 'train' ve 'eval' bölümlerinin 25 sınıf adı ve sıraları birebir örtüşüyor.")

    # 8.507 train ve 1.145 eval görselinin tamamında original_index, label ve SHA-256 tam doğrulaması
    EXPECTED_TRAIN_COUNT = 8507
    EXPECTED_EVAL_COUNT = 1145

    verify_records_match_hf_dataset(
        hf_train, train_records, "train", hf_label_names, expected_count=EXPECTED_TRAIN_COUNT
    )
    verify_records_match_hf_dataset(
        hf_eval, eval_records, "eval", hf_label_names, expected_count=EXPECTED_EVAL_COUNT
    )
    print("    ✓ Tüm eğitim ve doğrulama örneklerinin bütünlük doğrulaması eksiksiz tamamlandı.")

    # 4. Kategori Dağılımı ve Sınıf Ağırlıkları
    class_weights, train_counts = compute_class_weights(
        train_records, LABEL_TO_IDX, NUM_CLASSES
    )
    print(f"\n{LINE}")
    print("  3) Kategori Dağılımı ve Ters Frekans Ağırlıkları (Class Weights)")
    print(LINE)
    for idx, name in enumerate(CLASS_NAMES, start=1):
        cnt = train_counts[name]
        w = class_weights[LABEL_TO_IDX[name]].item()
        print(f"    {idx:<2}. {name:<18s} : {cnt:>5d} örnek  (Ağırlık: {w:.4f})")

    # 5. Dataset ve DataLoader Oluşturma
    train_transform, eval_transform = get_transforms()

    train_dataset = TurkishFood25Dataset(
        hf_dataset=hf_train,
        records=train_records,
        label_to_idx=LABEL_TO_IDX,
        transform=train_transform,
    )
    eval_dataset = TurkishFood25Dataset(
        hf_dataset=hf_eval,
        records=eval_records,
        label_to_idx=LABEL_TO_IDX,
        transform=eval_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    # 6. Model, Kayıp Fonksiyonu ve Optimizer
    model = create_model(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=1e-6
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 7. Eğitim Döngüsü
    print(f"\n{DOUBLE_LINE}")
    print("  Eğitim Başlatılıyor...")
    print(DOUBLE_LINE)

    best_macro_f1 = -1.0
    best_epoch = 0
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_metrics = None
    patience_counter = 0

    history_records = []

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()
        avg_train_loss = train_loss / len(train_dataset)

        # Doğrulama adımı
        val_loss, val_metrics = evaluate(model, eval_loader, criterion, device)
        epoch_time = time.time() - epoch_start

        current_f1 = val_metrics["macro_f1"]
        current_acc = val_metrics["accuracy"]

        history_records.append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
            "val_accuracy": current_acc,
            "val_macro_f1": current_f1,
            "val_macro_precision": val_metrics["macro_precision"],
            "val_macro_recall": val_metrics["macro_recall"],
            "lr": current_lr,
            "epoch_time_seconds": round(epoch_time, 2),
        })

        # Epoch özeti
        print(f"\n{LINE}")
        print(
            f"  Epoch [{epoch:02d}/{MAX_EPOCHS:02d}] — "
            f"Süre: {epoch_time:.1f}s | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: %{current_acc*100:.2f} | "
            f"Val Macro-F1: %{current_f1*100:.2f}"
        )
        print(LINE)

        # Kategori metrik tablosu
        print_metrics_table(val_metrics, CLASS_NAMES)

        # En iyi model seçimi (Doğrulama Macro-F1 skoruna göre)
        if current_f1 > best_macro_f1:
            best_macro_f1 = current_f1
            best_epoch = epoch
            best_val_loss = val_loss
            best_val_acc = current_acc
            best_metrics = val_metrics
            patience_counter = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "label_to_idx": LABEL_TO_IDX,
                "idx_to_label": IDX_TO_LABEL,
                "num_classes": NUM_CLASSES,
                "best_macro_f1": best_macro_f1,
                "val_loss": val_loss,
                "val_accuracy": current_acc,
                "val_metrics": val_metrics,
                "arch": "mobilenet_v3_small",
                "hyperparameters": {
                    "image_size": IMAGE_SIZE,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "max_epochs": MAX_EPOCHS,
                    "patience": PATIENCE,
                    "seed": SEED,
                    "loss": "CrossEntropyLoss with balanced class weights",
                },
            }
            torch.save(checkpoint, BEST_MODEL_PATH)
            print(f"\n    ⭐ [YENİ EN İYİ MODEL] Macro-F1: %{best_macro_f1*100:.2f} — Kaydedildi: {BEST_MODEL_PATH.name}")
        else:
            patience_counter += 1
            print(
                f"\n    ℹ Macro-F1 iyileşmedi. Sabır sayacı: {patience_counter}/{PATIENCE} "
                f"(En iyi Macro-F1: %{best_macro_f1*100:.2f}, Epoch {best_epoch})"
            )

            if patience_counter >= PATIENCE:
                print(f"\n  🛑 Erken durdurma (Early Stopping) devreye girdi. Eğitim sonlandırıldı.")
                break

    # 8. Eğitim Geçmişini CSV Olarak Kaydet
    with open(HISTORY_CSV_PATH, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "val_accuracy",
                "val_macro_f1",
                "val_macro_precision",
                "val_macro_recall",
                "lr",
                "epoch_time_seconds",
            ],
        )
        writer.writeheader()
        writer.writerows(history_records)

    # 9. Confusion Matrix ve Metrik JSON Kaydı
    if best_metrics:
        save_confusion_matrix_csv(
            CONFUSION_CSV_PATH,
            best_metrics["confusion_matrix"],
            CLASS_NAMES,
        )

        metrics_payload = {
            "model_architecture": "mobilenet_v3_small",
            "num_classes": NUM_CLASSES,
            "class_names": CLASS_NAMES,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_macro_f1,
            "best_val_loss": best_val_loss,
            "best_val_accuracy": best_val_acc,
            "best_macro_precision": best_metrics["macro_precision"],
            "best_macro_recall": best_metrics["macro_recall"],
            "per_class": best_metrics["per_class"],
            "hyperparameters": {
                "image_size": IMAGE_SIZE,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "max_epochs": MAX_EPOCHS,
                "patience": PATIENCE,
                "seed": SEED,
                "loss": "CrossEntropyLoss with balanced class weights",
            },
            "evaluation_notice": (
                "These metrics are computed on the development validation set (clean_eval_25.csv). "
                "They do not guarantee generalization on an independent test set. "
                "Furthermore, this model is a closed-set 25-class classifier; OOD rejection must be "
                "separately evaluated using external food datasets."
            ),
        }
        with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    # 10. Nihai Özet Raporu
    print(f"\n{DOUBLE_LINE}")
    print("  Eğitim Tamamlandı — 25 Sınıflı Model Özeti")
    print(DOUBLE_LINE)
    print(f"  En Başarılı Epoch        : {best_epoch}")
    print(f"  En İyi Doğrulama Macro-F1: %{best_macro_f1*100:.2f}")
    print(f"  En İyi Doğrulama Accuracy: %{best_val_acc*100:.2f}")
    print(f"  Doğrulama Kaybı (Val Loss): {best_val_loss:.4f}")
    print(f"\n  Kaydedilen Dosyalar:")
    print(f"    • Model Checkpoint   : {BEST_MODEL_PATH}")
    print(f"    • Eğitim Geçmişi     : {HISTORY_CSV_PATH}")
    print(f"    • Nihai Metrikler    : {METRICS_JSON_PATH}")
    print(f"    • Karmaşıklık Matrisi: {CONFUSION_CSV_PATH}")

    print("\n  📢 METODOLOJİK UYARI:")
    print("     1. Doğrulama Performansı: Bu sonuçlar yalnızca geliştirme doğrulama kümesine aittir;")
    print("        bağımsız bir dış test performansı olarak yorumlanmamalıdır.")
    print("     2. 15 Sınıflı Model Karşılaştırması: 25 sınıflı ve 15 sınıflı modeller farklı veri")
    print("        kapsamlarına (sınıf sayısı ve dağılımı) sahip olduğundan doğrulama metrikleri doğrudan")
    print("        birebir başarı göstergesi olarak kıyaslanmamalıdır.")
    print("     3. OOD Durumu: Model 25 sınıf dışındaki yemekleri otomatik olarak reddedemez.")
    print("        OOD tespiti için ayrıca dedektör değerlendirmesi yapılmalıdır.")
    print(f"{DOUBLE_LINE}\n")


if __name__ == "__main__":
    train()
