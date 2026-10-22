#!/usr/bin/env python3
"""
NutriAI — Baseline Görüntü Sınıflandırma Eğitim Scripti
======================================================
Bu script, dört Türk yemeği kategorisini (biber_dolmasi, borek, manti, yaprak_sarma)
tanımak için önceden eğitilmiş MobileNetV3-Small modeli üzerinde transfer learning
yöntemiyle ilk baseline sınıflandırıcısını eğitir.

Temel Özellikler:
  1. Transfer Learning: ImageNet ağırlıklı torchvision MobileNetV3-Small omurgası.
  2. 4 Sınıflı Başlık: Son sınıflandırma katmanı 4 kategoriye uyarlanmıştır.
  3. Sabit Etiket Sırası: biber_dolmasi (0), borek (1), manti (2), yaprak_sarma (3).
  4. Temiz Veri Listeleri: 'ml/data/clean_train.csv' ve 'clean_eval.csv' kullanılır.
  5. Yalnızca 'train' ve 'eval' bölümleri Hugging Face önbelleğinden okunur ('test' açılmaz).
  6. Veri Artırma: Eğitim için RandomResizedCrop, Flip, Rotation, ColorJitter.
     Doğrulama için yalnızca Resize + CenterCrop + Normalize.
  7. ImageNet Normalizasyonu: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225].
  8. Sınıf Dengesizliği: Ters frekans ağırlıklı CrossEntropyLoss (balanced class weighting).
  9. Metrikler: Her epoch sonunda train/val loss, accuracy, precision, recall, F1 ve Confusion Matrix.
 10. Model Kaydı: En düşük doğrulama kaybına (val_loss) sahip model 'ml/models/' altına kaydedilir.
 11. Erken Durdurma (Early Stopping): Belirlenen epoch boyunca val_loss iyileşmezse durdurulur.
 12. Güvenlik & Doğrulama: Eğitim öncesinde train/eval CSV listeleri ve veri sızıntısı (leakage) kontrol edilir.
"""

from collections import defaultdict
import csv
import io
import json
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

DATASET_NAME = "yunusserhat/TurkishFoods-15"
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "hf_cache"
MODEL_DIR = Path(__file__).resolve().parent / "models"

TRAIN_CSV = DATA_DIR / "clean_train.csv"
EVAL_CSV = DATA_DIR / "clean_eval.csv"
BEST_MODEL_PATH = MODEL_DIR / "mobilenetv3_small_baseline.pt"
METRICS_PATH = MODEL_DIR / "baseline_metrics.json"

# Etiket sırası kesin ve sabittir
CLASS_NAMES = ["biber_dolmasi", "borek", "manti", "yaprak_sarma"]
NUM_CLASSES = len(CLASS_NAMES)
LABEL_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_LABEL = {i: name for i, name in enumerate(CLASS_NAMES)}

# Eğitim hiperparametreleri
SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-2
MAX_EPOCHS = 10
PATIENCE = 3  # Erken durdurma sabrı
NUM_WORKERS = 0  # Windows üzerinde sıfır worker ile güvenli okuma

# Terminal çıktı formatlayıcılar
LINE = "─" * 60
DOUBLE_LINE = "═" * 60


# ── Rastgelelik Tohumu (Seed) ─────────────────────────────────────────────────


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
            f"Lütfen önce 'ml/prepare_dataset.py' çalıştırılarak temiz listelerin üretildiğinden emin olun."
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
            sha = (row.get("sha256") or "").strip()

            if not idx_str or not label or not sha:
                raise ValueError(
                    f"❌ HATA: {csv_path.name} satır {row_num}: Boş veya eksik alan tespit edildi: {row}"
                )

            try:
                orig_idx = int(idx_str)
            except ValueError:
                raise ValueError(
                    f"❌ HATA: {csv_path.name} satır {row_num}: 'original_index' sayısal olmalıdır: '{idx_str}'"
                )

            if label not in LABEL_TO_IDX:
                raise ValueError(
                    f"❌ HATA: {csv_path.name} satır {row_num}: Tanımsız etiket '{label}'. "
                    f"Beklenen sınıflar: {CLASS_NAMES}"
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
            f"Eğitim başlatılamaz. Lütfen önce veri hazırlığını gözden geçirin."
        )


def verify_indices_in_bounds(
    records: list[dict],
    dataset_len: int,
    split_name: str,
) -> None:
    """CSV listesindeki indekslerin ilgili veri seti bölümünün sınırları içinde olduğunu doğrular."""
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


# ── Görsel Okuma ve PyTorch Dataset ───────────────────────────────────────────


def _safe_load_pil(example: dict) -> Image.Image:
    """Hugging Face örneğindeki görseli (bytes, path veya Pillow) RGB olarak açar.

    Açılan kaynak görseller uygun şekilde kapatılır ve bellekte bağımsız
    RGB görsel nesnesi döndürülür.
    """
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


class TurkishFoodDataset(Dataset):
    """Orijinal Hugging Face indeksleri üzerinden çalışan PyTorch Dataset sınıfı."""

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
            # Orijinal Pillow görseli her koşulda (başarılı veya hata) kapatılır
            if hasattr(pil_img, "close") and callable(pil_img.close):
                pil_img.close()

        return tensor_img, target


# ── Veri Dönüşümleri (Augmentation & ImageNet Normalizasyonu) ─────────────────


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """
    Eğitim için makul veri artırma, doğrulama için deterministik dönüşüm tanımlar.

     torchvision ImageNet normalizasyonu:
       mean = [0.485, 0.456, 0.406]
       std  = [0.229, 0.224, 0.225]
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
        transforms.Resize(256),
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
    Kategori dengesizliğini dengelemek için ters sınıf frekansı (balanced class weights) hesaplar:
      w_c = total_samples / (num_classes * count_c)

    Bu yaklaşım:
      - Az temsil edilen kategorilerin kayıp fonksiyonundaki (loss) cezasını artırır.
      - Çok temsil edilen kategorilerin baskısını dengeler.
      - Fazladan veri çoğaltma (oversampling) yapmadığı için epoch süresini uzatmaz ve
        eğitimi deterministik tutar.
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


# ── Model Mimarisi (MobileNetV3-Small Transfer Learning) ───────────────────────


def create_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    """
    Torchvision üzerinden ImageNet ağırlıklı MobileNetV3-Small yükler ve
    son sınıflandırma katmanını 4 kategoriye uyarlar.
    """
    try:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
    except AttributeError:
        # Eski torchvision sürümleri için geri uyumluluk
        model = models.mobilenet_v3_small(pretrained=True)

    # MobileNetV3 classifier son katmanı (Linear) 4 sınıfa yönlendirilir
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)

    return model


# ── Değerlendirme ve Metrik Hesaplama ──────────────────────────────────────────


def compute_metrics(
    all_preds: list[int],
    all_targets: list[int],
    num_classes: int,
    class_names: list[str],
) -> dict:
    """
    Doğruluk, precision, recall, F1-skoru ve confusion matrix hesaplar.

    Confusion Matrix eksenleri: Satırlar = Gerçek (True), Sütunlar = Tahmin (Pred)
    """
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
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "support": tp + fn,
        }

    macro_precision = sum(precisions) / num_classes
    macro_recall = sum(recalls) / num_classes
    macro_f1 = sum(f1s) / num_classes

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def print_confusion_matrix(cm: list[list[int]], class_names: list[str]) -> None:
    """Confusion matrix'i konsola okunabilir tablo olarak yazar."""
    header = f"    {'Gerçek \\ Tahmin':<18s} " + " ".join(f"{name[:9]:>9s}" for name in class_names)
    print(header)
    print("    " + "-" * (len(header) - 4))
    for i, name in enumerate(class_names):
        row_str = f"    {name[:17]:<18s} " + " ".join(f"{cm[i][j]:>9d}" for j in range(len(class_names)))
        print(row_str)


def print_metrics_table(metrics: dict, class_names: list[str]) -> None:
    """Kategori bazlı precision, recall ve F1 tablosunu yazdırır."""
    print(f"\n    {'Kategori':<18s} {'Precision':>10s} {'Recall':>10s} {'F1-Score':>10s} {'Destek':>8s}")
    print(f"    {'-'*18} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
    for name in class_names:
        m = metrics["per_class"][name]
        print(
            f"    {name:<18s} "
            f"{m['precision']*100:>9.2f}% "
            f"{m['recall']*100:>9.2f}% "
            f"{m['f1_score']*100:>9.2f}% "
            f"{m['support']:>8d}"
        )
    print(f"    {'-'*18} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
    print(
        f"    {'Macro Ortalama':<18s} "
        f"{metrics['macro_precision']*100:>9.2f}% "
        f"{metrics['macro_recall']*100:>9.2f}% "
        f"{metrics['macro_f1']*100:>9.2f}% "
        f"{sum(m['support'] for m in metrics['per_class'].values()):>8d}"
    )


# ── Değerlendirme Döngüsü ─────────────────────────────────────────────────────


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict]:
    """Doğrulama kümesinde kaybı ve detaylı sınıflandırma metriklerini hesaplar."""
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
    print("  NutriAI — Baseline Model Eğitimi (MobileNetV3-Small)")
    print(DOUBLE_LINE)

    # 1. Cihaz seçimi
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(0)
        print(f"  Cihaz            : GPU ({device_name})")
    else:
        print("  Cihaz            : CPU")

    print(f"  Görüntü Boyutu   : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  Batch Size       : {BATCH_SIZE}")
    print(f"  Maksimum Epoch   : {MAX_EPOCHS}")
    print(f"  Erken Durdurma   : {PATIENCE} epoch sabır")
    print(f"  Öğrenme Oranı    : {LEARNING_RATE}")
    print(f"  Sabit Tohum      : {SEED}")

    # 2. CSV listelerinin doğrulanması
    print(f"\n{LINE}")
    print("  1) Temiz CSV Listelerinin Doğrulanması")
    print(LINE)
    train_records = load_and_validate_csv(TRAIN_CSV, "train")
    eval_records = load_and_validate_csv(EVAL_CSV, "eval")
    verify_no_data_leakage(train_records, eval_records)
    print(f"    ✓ train listesi doğrulandı: {len(train_records):,} örnek")
    print(f"    ✓ eval listesi doğrulandı : {len(eval_records):,} örnek")
    print("    ✓ Veri sızıntısı (leakage) kontrolü: Sıfır ortak görsel tespit edildi.")

    # 3. Hugging Face önbelleğinden yalnızca 'train' ve 'eval' yüklenmesi
    print(f"\n{LINE}")
    print("  2) Hugging Face Önbelleğinden Bölümlerin Yüklenmesi")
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

    # İndekslerin veri seti sınırlarında olduğunu doğrula
    verify_indices_in_bounds(train_records, len(hf_train), "train")
    verify_indices_in_bounds(eval_records, len(hf_eval), "eval")
    print(
        f"    ✓ İndeks sınır denetimi başarılı: train (0-{len(hf_train)-1}), "
        f"eval (0-{len(hf_eval)-1})."
    )

    # 4. Kategori dağılımı ve ağırlıklandırma
    class_weights, train_counts = compute_class_weights(
        train_records, LABEL_TO_IDX, NUM_CLASSES
    )
    print(f"\n{LINE}")
    print("  3) Kategori Dağılımı ve Sınıf Ağırlıkları (Class Weights)")
    print(LINE)
    for name in CLASS_NAMES:
        idx = LABEL_TO_IDX[name]
        cnt = train_counts[name]
        w = class_weights[idx].item()
        print(f"    {name:<18s} : {cnt:>5d} örnek  (Ağırlık: {w:.4f})")

    # 5. Dataset ve DataLoader oluşturma
    train_transform, eval_transform = get_transforms()

    train_dataset = TurkishFoodDataset(
        hf_dataset=hf_train,
        records=train_records,
        label_to_idx=LABEL_TO_IDX,
        transform=train_transform,
    )
    eval_dataset = TurkishFoodDataset(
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

    # Model çıktı dizini
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 7. Eğitim Döngüsü
    print(f"\n{DOUBLE_LINE}")
    print("  Eğitim Başlatılıyor...")
    print(DOUBLE_LINE)

    best_val_loss = float("inf")
    best_epoch = 0
    best_metrics = None
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0

        for batch_idx, (images, targets) in enumerate(train_loader):
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        scheduler.step()
        avg_train_loss = train_loss / len(train_dataset)

        # Doğrulama adımı
        val_loss, val_metrics = evaluate(model, eval_loader, criterion, device)
        epoch_time = time.time() - epoch_start

        # Epoch özeti
        print(f"\n{LINE}")
        print(
            f"  Epoch [{epoch:02d}/{MAX_EPOCHS:02d}] — "
            f"Süre: {epoch_time:.1f}s | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_metrics['accuracy']*100:.2f}%"
        )
        print(LINE)

        # Kategori metrikleri ve Confusion Matrix
        print_metrics_table(val_metrics, CLASS_NAMES)
        print("\n    Confusion Matrix:")
        print_confusion_matrix(val_metrics["confusion_matrix"], CLASS_NAMES)

        # En iyi model kontrolü (val_loss'a göre)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_metrics = val_metrics
            patience_counter = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "label_to_idx": LABEL_TO_IDX,
                "best_val_loss": best_val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_metrics": val_metrics,
                "arch": "mobilenet_v3_small",
            }
            torch.save(checkpoint, BEST_MODEL_PATH)
            print(f"\n    ⭐ [YENİ EN İYİ MODEL] Kaydedildi: {BEST_MODEL_PATH}")
        else:
            patience_counter += 1
            print(
                f"\n    ℹ İyileşme olmadı. Sabır sayacı: {patience_counter}/{PATIENCE} "
                f"(En iyi val_loss: {best_val_loss:.4f}, Epoch {best_epoch})"
            )

            if patience_counter >= PATIENCE:
                print(f"\n  🛑 Erken durdurma (Early Stopping) devreye girdi. Eğitim sonlandırıldı.")
                break

    # 8. Eğitim Sonu Raporu ve JSON Kaydı
    print(f"\n{DOUBLE_LINE}")
    print("  Eğitim Tamamlandı — Nihai Değerlendirme")
    print(DOUBLE_LINE)
    print(f"  En Başarılı Epoch  : {best_epoch}")
    print(f"  En Düşük Val Loss  : {best_val_loss:.4f}")
    if best_metrics:
        print(f"  En İyi Val Accuracy: {best_metrics['accuracy']*100:.2f}%")
        print(f"  En İyi Macro F1    : {best_metrics['macro_f1']*100:.2f}%")

    if best_metrics:
        metrics_payload = {
            "model_architecture": "mobilenet_v3_small",
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_accuracy": best_metrics["accuracy"],
            "best_macro_f1": best_metrics["macro_f1"],
            "best_macro_precision": best_metrics["macro_precision"],
            "best_macro_recall": best_metrics["macro_recall"],
            "per_class": best_metrics["per_class"],
            "confusion_matrix": best_metrics["confusion_matrix"],
            "hyperparameters": {
                "image_size": IMAGE_SIZE,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "max_epochs": MAX_EPOCHS,
                "patience": PATIENCE,
                "seed": SEED,
            },
        }
        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2, ensure_ascii=False)
        print(f"  Nihai Metrikler     : {METRICS_PATH}")

    print(f"  En Başarılı Model   : {BEST_MODEL_PATH}")
    print(f"{DOUBLE_LINE}\n")


if __name__ == "__main__":
    train()
