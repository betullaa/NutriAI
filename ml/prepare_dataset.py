#!/usr/bin/env python3
"""
NutriAI — Veri Seti Hazırlama ve Temizleme Scripti
==================================================
Bu script, 'yunusserhat/TurkishFoods-15' veri setinin 4 hedef kategorisini
(biber_dolmasi, borek, manti, yaprak_sarma) model eğitimi öncesinde temizler:

  1. Hugging Face önbelleğinden ('ml/data/hf_cache') yalnızca 'train' ve 'eval'
     bölümlerini okur ('test' bölümüne dokunmaz).
  2. SHA-256 hash yöntemiyle görselleri normalleştirerek karşılaştırır.
  3. 'train' içindeki birebir tekrarlarda görselin yalnızca 1 kopyasını bırakır.
  4. 'train' ile 'eval' arasında ortak bulunan görselleri 'train'den çıkarır
     (data leakage önleme); doğrulama ('eval') bölümünü korur.
  5. Aynı görsele farklı etiket atanmış durumları (etiket çelişkisi) tespit eder,
     otomatik karar vermez ve eğitim listesine dahil etmeden ayrı raporlar.
  6. Temizlenmiş eğitim ve doğrulama indekslerini 'ml/data/clean_train.csv' ve
     'ml/data/clean_eval.csv' dosyalarına kaydeder.
  7. Orijinal veri setini veya görselleri asla değiştirmez veya silmez.
"""

from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import sys

from datasets import Image as DatasetImage, load_dataset
from PIL import Image

# ── Yapılandırma ──────────────────────────────────────────────────────────────

DATASET_NAME = "yunusserhat/TurkishFoods-15"
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "hf_cache"

TARGET_CATEGORIES = {"biber_dolmasi", "borek", "manti", "yaprak_sarma"}
SPLITS_TO_PROCESS = ["train", "eval"]

CLEAN_TRAIN_CSV = DATA_DIR / "clean_train.csv"
CLEAN_EVAL_CSV = DATA_DIR / "clean_eval.csv"
LABEL_CONFLICTS_CSV = DATA_DIR / "label_conflicts.csv"

LINE = "─" * 60
DOUBLE_LINE = "═" * 60


# ── Veri Yapısı ───────────────────────────────────────────────────────────────


@dataclass
class SampleRecord:
    split: str
    original_index: int
    label: str
    sha256: str | None
    is_corrupt: bool = False


# ── Yardımcı Fonksiyonlar (audit_dataset.py ile uyumlu) ────────────────────────


def _image_hash(img: Image.Image) -> str | None:
    """Görselin ham piksel verisinden SHA-256 özeti üretir.

    Tutarlı hash elde etmek için görsel RGB'ye çevrilir ve PNG olarak
    bellekte kodlanır. Hata durumunda None döner.
    """
    try:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return hashlib.sha256(buf.getvalue()).hexdigest()
    except Exception:
        return None


def _resolve_label(example: dict, label_names: list[str] | None) -> str:
    """Örnekten kategori adını çıkarır."""
    label = example.get("label")
    if label_names is not None and isinstance(label, int):
        return label_names[label]
    return str(label)


def _open_from_raw(raw: dict) -> Image.Image | None:
    """Ham veri sözlüğünden (bytes veya path) Pillow görseli açar."""
    img_bytes = raw.get("bytes")
    if img_bytes:
        return Image.open(io.BytesIO(img_bytes))

    img_path = raw.get("path")
    if img_path and os.path.isfile(img_path):
        return Image.open(img_path)

    return None


def _safe_open_image(example: dict) -> Image.Image | None:
    """Görseli kontrollü açar, doğrular ve yükler; bozuksa None döner."""
    raw = example.get("image")
    if raw is None:
        return None

    try:
        if isinstance(raw, dict):
            img = _open_from_raw(raw)
        elif isinstance(raw, Image.Image):
            img = raw
        else:
            return None

        if img is None:
            return None

        # Doğrulama adımı
        img.verify()
        img.close()

        # Yeniden aç ve pikselleri yükle
        if isinstance(raw, dict):
            img = _open_from_raw(raw)
        elif isinstance(raw, Image.Image):
            img = raw
        else:
            return None

        if img is None:
            return None

        img.load()
        return img
    except Exception:
        return None


# ── Bölüm Tarama Fonksiyonu ───────────────────────────────────────────────────


def scan_split(
    dataset,
    split_name: str,
    label_names: list[str] | None,
) -> list[SampleRecord]:
    """Bölümdeki hedef kategorilere ait örnekleri tarar ve SHA-256 hashlerini üretir."""
    print(f"\n  🔍  '{split_name}' bölümü taranıyor ({len(dataset):,} toplam örnek)...")

    dataset = dataset.cast_column("image", DatasetImage(decode=False))
    records: list[SampleRecord] = []

    for idx, example in enumerate(dataset):
        label_str = _resolve_label(example, label_names)
        if label_str not in TARGET_CATEGORIES:
            continue

        img = _safe_open_image(example)
        if img is None:
            records.append(
                SampleRecord(
                    split=split_name,
                    original_index=idx,
                    label=label_str,
                    sha256=None,
                    is_corrupt=True,
                )
            )
            continue

        try:
            h_val = _image_hash(img)
            records.append(
                SampleRecord(
                    split=split_name,
                    original_index=idx,
                    label=label_str,
                    sha256=h_val,
                    is_corrupt=(h_val is None),
                )
            )
        finally:
            img.close()

    print(f"      Hedef kategoriye uyan örnek sayısı: {len(records):,}")
    return records


# ── Temizleme ve Filtreleme Mantığı ───────────────────────────────────────────


def clean_dataset(
    train_records: list[SampleRecord],
    eval_records: list[SampleRecord],
) -> tuple[
    list[SampleRecord],  # clean_train
    list[SampleRecord],  # clean_eval
    list[SampleRecord],  # intra_train_duplicates
    list[SampleRecord],  # intra_eval_duplicates
    list[SampleRecord],  # cross_split_leakage (train'den çıkarılan)
    list[SampleRecord],  # label_conflicts
    list[SampleRecord],  # corrupt_samples
]:
    """Tekrarları, sızıntıları ve çelişkili etiketleri ayıklar."""
    all_records = train_records + eval_records

    # 1. Bozuk görselleri ayır
    corrupt_samples = [r for r in all_records if r.is_corrupt or not r.sha256]
    valid_records = [r for r in all_records if not r.is_corrupt and r.sha256]

    # 2. SHA-256 hash'lerine göre grupla
    hash_to_records: dict[str, list[SampleRecord]] = defaultdict(list)
    for r in valid_records:
        hash_to_records[r.sha256].append(r)

    # 3. Çelişkili etiket kontrolü (aynı hash, farklı kategori)
    conflicting_hashes: set[str] = set()
    label_conflicts: list[SampleRecord] = []

    for h, recs in hash_to_records.items():
        distinct_labels = {r.label for r in recs}
        if len(distinct_labels) > 1:
            conflicting_hashes.add(h)
            label_conflicts.extend(recs)

    # 4. 'eval' bölümündeki geçerli hash'leri topla (sızıntı tespiti için)
    eval_hashes: set[str] = {
        r.sha256
        for r in eval_records
        if not r.is_corrupt and r.sha256 and r.sha256 not in conflicting_hashes
    }

    # 5. 'train' listesini filtrele
    clean_train: list[SampleRecord] = []
    intra_train_duplicates: list[SampleRecord] = []
    cross_split_leakage: list[SampleRecord] = []
    seen_train_hashes: set[str] = set()

    for r in train_records:
        if r.is_corrupt or not r.sha256:
            continue

        # Etiket çelişkisi varsa dahil etme
        if r.sha256 in conflicting_hashes:
            continue

        # 'eval' içerisinde de varsa train'den çıkar (data leakage önleme)
        if r.sha256 in eval_hashes:
            cross_split_leakage.append(r)
            continue

        # Train içi kopya kontrolü: yalnızca ilk kopyayı tut
        if r.sha256 in seen_train_hashes:
            intra_train_duplicates.append(r)
            continue

        seen_train_hashes.add(r.sha256)
        clean_train.append(r)

    # 6. 'eval' listesini oluştur: yalnızca ilk kopyayı tut, tekrarları ayıkla
    clean_eval: list[SampleRecord] = []
    intra_eval_duplicates: list[SampleRecord] = []
    seen_eval_hashes: set[str] = set()

    for r in eval_records:
        if r.is_corrupt or not r.sha256:
            continue
        if r.sha256 in conflicting_hashes:
            continue

        # Eval içi kopya kontrolü: yalnızca ilk kopyayı tut
        if r.sha256 in seen_eval_hashes:
            intra_eval_duplicates.append(r)
            continue

        seen_eval_hashes.add(r.sha256)
        clean_eval.append(r)

    return (
        clean_train,
        clean_eval,
        intra_train_duplicates,
        intra_eval_duplicates,
        cross_split_leakage,
        label_conflicts,
        corrupt_samples,
    )


# ── CSV Kaydetme ─────────────────────────────────────────────────────────────


def save_to_csv(filepath: Path, records: list[SampleRecord]) -> None:
    """Temizlenmiş örnekleri CSV olarak yazar."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["original_index", "label", "sha256"])
        for r in records:
            writer.writerow([r.original_index, r.label, r.sha256])


def save_conflicts_csv(filepath: Path, conflicts: list[SampleRecord]) -> None:
    """Çelişkili etiket örneklerini CSV olarak yazar."""
    if not conflicts:
        return
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "original_index", "label", "sha256"])
        for r in conflicts:
            writer.writerow([r.split, r.original_index, r.label, r.sha256])


# ── Raporlama ─────────────────────────────────────────────────────────────────


def print_summary_report(
    train_records: list[SampleRecord],
    eval_records: list[SampleRecord],
    clean_train: list[SampleRecord],
    clean_eval: list[SampleRecord],
    intra_train_duplicates: list[SampleRecord],
    intra_eval_duplicates: list[SampleRecord],
    cross_split_leakage: list[SampleRecord],
    label_conflicts: list[SampleRecord],
    corrupt_samples: list[SampleRecord],
) -> None:
    """Denetim ve temizleme sonuçlarını özet tablo olarak yazdırır."""
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — Veri Seti Temizleme Raporu")
    print(DOUBLE_LINE)

    # 1) Başlangıç Sayıları
    print(f"\n{LINE}")
    print("  1) Başlangıç Görsel Sayıları (4 Hedef Kategori)")
    print(LINE)

    def _cat_counts(recs: list[SampleRecord]) -> dict[str, int]:
        c: dict[str, int] = defaultdict(int)
        for r in recs:
            c[r.label] += 1
        return c

    train_c = _cat_counts(train_records)
    eval_c = _cat_counts(eval_records)

    print(f"    {'Kategori':<20s}  {'train':>8s}  {'eval':>8s}  {'TOPLAM':>8s}")
    print(f"    {'-'*20}  {'-'*8}  {'-'*8}  {'-'*8}")
    for cat in sorted(TARGET_CATEGORIES):
        t_cnt = train_c.get(cat, 0)
        e_cnt = eval_c.get(cat, 0)
        print(f"    {cat:<20s}  {t_cnt:>8,}  {e_cnt:>8,}  {t_cnt + e_cnt:>8,}")
    print(f"    {'-'*20}  {'-'*8}  {'-'*8}  {'-'*8}")
    print(
        f"    {'TOPLAM':<20s}  {len(train_records):>8,}  {len(eval_records):>8,}  "
        f"{len(train_records) + len(eval_records):>8,}"
    )

    # 2) Çıkarılan / Ayrılan Öğeler
    print(f"\n{LINE}")
    print("  2) Temizleme ve Ayıklama Detayları")
    print(LINE)
    print(
        f"    Bozuk / okunamayan görseller               : {len(corrupt_samples):>5,}"
    )
    print(
        f"    Train içi birebir tekrarlar (çıkarılan)    : {len(intra_train_duplicates):>5,}"
    )
    print(
        f"    Eval içi birebir tekrarlar (çıkarılan)     : {len(intra_eval_duplicates):>5,}"
    )
    print(
        f"    Train-Eval ortak görseller (train'den sil) : {len(cross_split_leakage):>5,}"
    )
    print(
        f"    Etiket çelişkisi tespit edilen örnekler    : {len(label_conflicts):>5,}"
    )

    if label_conflicts:
        print("\n    ⚠  Çelişkili Görseller (Farklı etiketli aynı hash'ler):")
        conflicts_by_hash: dict[str, list[SampleRecord]] = defaultdict(list)
        for r in label_conflicts:
            conflicts_by_hash[r.sha256].append(r)
        for h, recs in conflicts_by_hash.items():
            desc = ", ".join(f"{r.split}[{r.original_index}]={r.label}" for r in recs)
            print(f"       SHA-256 …{h[:12]} → {desc}")

    # 3) Kalan Temiz Veri Sayıları
    print(f"\n{LINE}")
    print("  3) Kalan Temiz Görsel Sayıları (Kullanıma Hazır)")
    print(LINE)
    clean_t_c = _cat_counts(clean_train)
    clean_e_c = _cat_counts(clean_eval)

    print(f"    {'Kategori':<20s}  {'train':>8s}  {'eval':>8s}  {'TOPLAM':>8s}")
    print(f"    {'-'*20}  {'-'*8}  {'-'*8}  {'-'*8}")
    for cat in sorted(TARGET_CATEGORIES):
        t_cnt = clean_t_c.get(cat, 0)
        e_cnt = clean_e_c.get(cat, 0)
        print(f"    {cat:<20s}  {t_cnt:>8,}  {e_cnt:>8,}  {t_cnt + e_cnt:>8,}")
    print(f"    {'-'*20}  {'-'*8}  {'-'*8}  {'-'*8}")
    print(
        f"    {'TOPLAM':<20s}  {len(clean_train):>8,}  {len(clean_eval):>8,}  "
        f"{len(clean_train) + len(clean_eval):>8,}"
    )

    # 4) Kaydedilen Dosyalar
    print(f"\n{LINE}")
    print("  4) Kaydedilen CSV Listeleri")
    print(LINE)
    print(f"    Eğitim listesi   : {CLEAN_TRAIN_CSV} ({len(clean_train):,} satır)")
    print(f"    Doğrulama listesi: {CLEAN_EVAL_CSV} ({len(clean_eval):,} satır)")
    if label_conflicts:
        print(f"    Çelişki listesi  : {LABEL_CONFLICTS_CSV} ({len(label_conflicts):,} satır)")
    print(f"{DOUBLE_LINE}\n")


# ── Giriş Noktası ────────────────────────────────────────────────────────────


def main() -> None:
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — Veri Seti Hazırlığı")
    print(DOUBLE_LINE)
    print(f"  Veri seti        : {DATASET_NAME}")
    print(f"  Önbellek dizini  : {CACHE_DIR}")
    print(f"  Hedef kategoriler: {', '.join(sorted(TARGET_CATEGORIES))}")
    print(f"  Bölümler         : {', '.join(SPLITS_TO_PROCESS)}")
    print("  Not              : 'test' bölümü denetime/eğitime dahil edilmez.")

    # Yalnızca 'train' ve 'eval' bölümlerini ayrı ayrı yükle ('test' yüklenmez)
    records_by_split: dict[str, list[SampleRecord]] = {}
    for split_name in SPLITS_TO_PROCESS:
        try:
            ds = load_dataset(
                DATASET_NAME,
                split=split_name,
                cache_dir=str(CACHE_DIR),
            )
        except Exception as exc:
            print(f"\n  ❌  '{split_name}' bölümü yüklenemedi: {exc}")
            sys.exit(1)

        label_names = None
        if hasattr(ds, "features") and "label" in ds.features:
            feat = ds.features["label"]
            if hasattr(feat, "names"):
                label_names = feat.names

        records_by_split[split_name] = scan_split(ds, split_name, label_names)

    train_records = records_by_split["train"]
    eval_records = records_by_split["eval"]

    # Filtreleme ve temizleme adımı
    (
        clean_train,
        clean_eval,
        intra_train_duplicates,
        intra_eval_duplicates,
        cross_split_leakage,
        label_conflicts,
        corrupt_samples,
    ) = clean_dataset(train_records, eval_records)

    # CSV olarak kaydet
    save_to_csv(CLEAN_TRAIN_CSV, clean_train)
    save_to_csv(CLEAN_EVAL_CSV, clean_eval)
    if label_conflicts:
        save_conflicts_csv(LABEL_CONFLICTS_CSV, label_conflicts)

    # Rapor yazdır
    print_summary_report(
        train_records=train_records,
        eval_records=eval_records,
        clean_train=clean_train,
        clean_eval=clean_eval,
        intra_train_duplicates=intra_train_duplicates,
        intra_eval_duplicates=intra_eval_duplicates,
        cross_split_leakage=cross_split_leakage,
        label_conflicts=label_conflicts,
        corrupt_samples=corrupt_samples,
    )


if __name__ == "__main__":
    main()
