#!/usr/bin/env python3
"""
NutriAI — 15 Sınıflı Veri Seti Hazırlama ve Temizleme Scripti
=============================================================
Bu script, NutriAI modelini 4 sınıftan TurkishFoods-15 veri setindeki 15 sınıfın
tamamına genişletmek üzere 'train' ve 'eval' bölümlerini temizler ve hazırlar:

  Hedef 15 Kategori:
    biber_dolmasi, borek, cig_kofte, enginar, hamsi, hunkar_begendi,
    icli_kofte, ispanak, kebap, kisir, kuru_fasulye, lokum, manti,
    simit, yaprak_sarma

Temel Kurallar ve Güvenlik Önlemleri:
  1. Hugging Face önbelleğinden ('ml/data/hf_cache') yalnızca 'train' ve 'eval'
     bölümleri yüklenir. 'test' bölümüne kesinlikle dokunulmaz.
  2. Önceki veri temizleme adımlarıyla tam uyumlu şekilde RGB PNG normalizasyonu
     üzerinden SHA-256 hash özeti hesaplanır.
  3. 'train' ve 'eval' içindeki birebir kopyalar tespit edilir; ilk kopyalar tutulup
     sonrakiler ayıklanır.
  4. 'train' ile 'eval' arasında ortak bulunan görseller (data leakage) tespit
     edilir; doğrulama güvenliğini korumak için ortak kareler 'train'den çıkarılır,
     'eval'de tutulur.
  5. Aynı görsele birden fazla farklı kategori etiketi atanmışsa 'etiket çelişkisi'
     olarak işaretlenir; otomatik keyfi karar verilmez, temiz listelerden çıkarılır
     ve 'ml/data/label_conflicts_15.csv' dosyasına kaydedilir.
  6. Orijinal veri seti veya görseller asla değiştirilmez veya silinmez.
  7. Mevcut 4 sınıflı modelin verileri ('clean_train.csv', 'clean_eval.csv',
     'ood_eval.csv') kesinlikle ezilmez; çıktılar ayrı dosyalara kaydedilir:
       - 'ml/data/clean_train_15.csv'
       - 'ml/data/clean_eval_15.csv'

Önemli Metodolojik Uyarı:
  Önceki 4 sınıflı deneylerde OOD (dağılım dışı) olarak ele alınan 11 kategori
  artık yeni 15 sınıflı model için 'bilinen sınıflar' (In-Distribution / ID)
  haline gelmektedir. Eski 4 sınıflı modelin OOD değerlendirme sonuçları ve
  AUROC metrikleri yeni 15 sınıflı model için kullanılamaz.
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

# ── Yapılandırma ve Sabitler ──────────────────────────────────────────────────

DATASET_NAME = "yunusserhat/TurkishFoods-15"
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "hf_cache"

# Mevcut 4 sınıflı dosyalar (korunur, üzerine yazılmaz)
LEGACY_CLEAN_TRAIN_CSV = DATA_DIR / "clean_train.csv"
LEGACY_CLEAN_EVAL_CSV = DATA_DIR / "clean_eval.csv"
LEGACY_OOD_EVAL_CSV = DATA_DIR / "ood_eval.csv"

# Yeni 15 sınıflı hedef dosyalar
CLEAN_TRAIN_15_CSV = DATA_DIR / "clean_train_15.csv"
CLEAN_EVAL_15_CSV = DATA_DIR / "clean_eval_15.csv"
LABEL_CONFLICTS_15_CSV = DATA_DIR / "label_conflicts_15.csv"

# 15 Türk Yemeği Sınıfı (Alfabetik sıra)
ALL_15_CLASSES = sorted([
    "biber_dolmasi",
    "borek",
    "cig_kofte",
    "enginar",
    "hamsi",
    "hunkar_begendi",
    "icli_kofte",
    "ispanak",
    "kebap",
    "kisir",
    "kuru_fasulye",
    "lokum",
    "manti",
    "simit",
    "yaprak_sarma",
])

TARGET_CATEGORIES = set(ALL_15_CLASSES)
SPLITS_TO_PROCESS = ["train", "eval"]

LINE = "─" * 68
DOUBLE_LINE = "═" * 68


# ── Veri Yapısı ───────────────────────────────────────────────────────────────


@dataclass
class SampleRecord:
    split: str
    original_index: int
    label: str
    sha256: str | None
    is_corrupt: bool = False


# ── Görsel Doğrulama ve Hash Fonksiyonları ─────────────────────────────────────


def _image_hash(img: Image.Image) -> str | None:
    """
    Görselin ham piksel verisinden SHA-256 özeti üretir.
    Önceki veri temizleme adımlarıyla tam tutarlılık için görsel RGB'ye çevrilir
    ve bellekte PNG formatında kodlanır.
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

        # Doğrulama (verify)
        img.verify()
        img.close()

        # Yeniden aç ve piksel verilerini belleğe yükle (load)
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


# ── Sınıf Doğrulama Fonksiyonu ───────────────────────────────────────────────


def verify_dataset_classes(
    split_datasets: dict[str, any],
    expected_classes: set[str],
) -> dict[str, list[str]]:
    """
    Hugging Face 'train' ve 'eval' bölümlerindeki sınıf adlarını doğrular:
      - features['label'].names mevcut ve dolu olmalıdır.
      - Sınıf adları expected_classes (ALL_15_CLASSES) ile küme olarak birebir örtüşmelidir.
      - 'train' ve 'eval' bölümlerinin sınıf listeleri birbirinin tıpatıp aynısı olmalıdır.
    Herhangi bir eksiklik, beklenmeyen kategori veya uyuşmazlıkta açıklayıcı ValueError verir.
    """
    split_label_names = {}

    for split_name, ds in split_datasets.items():
        if not hasattr(ds, "features") or "label" not in ds.features:
            raise ValueError(f"❌ HATA: '{split_name}' bölümünde 'label' özelliği bulunamadı!")

        feat = ds.features["label"]
        if not hasattr(feat, "names") or not feat.names:
            raise ValueError(
                f"❌ HATA: '{split_name}' bölümündeki 'label' özelliğinde sınıf adları (.names) tanımlı değil!"
            )

        actual_classes = list(feat.names)
        actual_set = set(actual_classes)

        missing_classes = expected_classes - actual_set
        unexpected_classes = actual_set - expected_classes

        if missing_classes or unexpected_classes:
            err_msg = [
                f"❌ SINIF TANIMI HATASI: '{split_name}' bölümündeki sınıflar beklenen 15 sınıfla uyuşmuyor!"
            ]
            if missing_classes:
                err_msg.append(f"   Eksik kategoriler ({len(missing_classes)}): {sorted(missing_classes)}")
            if unexpected_classes:
                err_msg.append(f"   Beklenmeyen kategoriler ({len(unexpected_classes)}): {sorted(unexpected_classes)}")
            raise ValueError("\n".join(err_msg))

        split_label_names[split_name] = actual_classes

    # train ve eval arasında liste ve sıra karşılaştırması
    train_names = split_label_names.get("train")
    eval_names = split_label_names.get("eval")

    if train_names is not None and eval_names is not None and train_names != eval_names:
        raise ValueError(
            f"❌ BÖLÜMLER ARASI SINIF UYUŞMAZLIĞI:\n"
            f"   'train' ve 'eval' bölümlerinin sınıf isimleri/sıraları birbirinden farklı!\n"
            f"   train: {train_names}\n"
            f"   eval : {eval_names}"
        )

    return split_label_names


# ── Bölüm Tarama Fonksiyonu ───────────────────────────────────────────────────


def scan_split(
    dataset,
    split_name: str,
    label_names: list[str] | None,
) -> list[SampleRecord]:
    """Bölümdeki tüm 15 kategoriye ait örnekleri tarar ve SHA-256 özetlerini üretir."""
    print(f"\n  🔍  '{split_name}' bölümü taranıyor ({len(dataset):,} toplam örnek)...")

    dataset = dataset.cast_column("image", DatasetImage(decode=False))
    records: list[SampleRecord] = []

    for idx, example in enumerate(dataset):
        label_str = _resolve_label(example, label_names)

        # 15 sınıf dışındaki beklenmeyen etiketleri denetle (sessiz atlama yerine ValueError)
        if label_str not in TARGET_CATEGORIES:
            raise ValueError(
                f"❌ BEKLENMEYEN ETİKET: '{split_name}' bölümünde indeks {idx} için "
                f"geçersiz kategori tespit edildi: '{label_str}'.\n"
                f"Beklenen 15 sınıf: {sorted(TARGET_CATEGORIES)}"
            )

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
            if hasattr(img, "close") and callable(img.close):
                img.close()

    print(f"      15 kategoriye uyan örnek sayısı: {len(records):,}")
    return records


# ── Temizleme ve Ayıklama Mantığı ─────────────────────────────────────────────


def clean_15class_dataset(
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
    """
    15 sınıf için kopyaları, sızıntıları ve etiket çelişkilerini ayıklar:
      - Bozuk görseller çıkarılır.
      - Aynı hash farklı kategorilere atanmışsa etiket çelişkisi sayılır ve çıkarılır.
      - Eval bölümündeki hash'ler train'den çıkarılarak veri sızıntısı (leakage) önlenir.
      - Train ve eval içindeki mükerrer kopyalardan yalnızca ilk örnek korunur.
    """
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


def save_clean_csv(filepath: Path, records: list[SampleRecord]) -> None:
    """Temizlenmiş örnekleri CSV olarak yazar (original_index,label,sha256)."""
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


# ── Raporlama ve Özet Fonksiyonu ──────────────────────────────────────────────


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
    """15 sınıf temizleme sonuçlarını özet tablo olarak konsola yazdırır."""
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — 15 Sınıflı Veri Seti Temizleme Raporu")
    print(DOUBLE_LINE)

    def _cat_counts(recs: list[SampleRecord]) -> dict[str, int]:
        c: dict[str, int] = defaultdict(int)
        for r in recs:
            c[r.label] += 1
        return c

    train_c = _cat_counts(train_records)
    eval_c = _cat_counts(eval_records)
    clean_t_c = _cat_counts(clean_train)
    clean_e_c = _cat_counts(clean_eval)

    # 1) Başlangıç Sayıları
    print(f"\n{LINE}")
    print("  1) Başlangıç Görsel Sayıları (15 Kategori)")
    print(LINE)
    print(f"    {'#':<3} {'Kategori':<18} {'train':>8} {'eval':>8} {'TOPLAM':>8}")
    print(f"    {'-'*3} {'-'*18} {'-'*8} {'-'*8} {'-'*8}")
    for idx, cat in enumerate(ALL_15_CLASSES, start=1):
        t_cnt = train_c.get(cat, 0)
        e_cnt = eval_c.get(cat, 0)
        print(f"    {idx:<3} {cat:<18} {t_cnt:>8,} {e_cnt:>8,} {t_cnt + e_cnt:>8,}")
    print(f"    {'-'*3} {'-'*18} {'-'*8} {'-'*8} {'-'*8}")
    print(
        f"    {'':<3} {'TOPLAM':<18} {len(train_records):>8,} {len(eval_records):>8,} "
        f"{len(train_records) + len(eval_records):>8,}"
    )

    # 2) Çıkarılan / Ayrılan Öğeler
    print(f"\n{LINE}")
    print("  2) Temizleme ve Ayıklama Detayları")
    print(LINE)
    print(f"    • Bozuk / okunamayan görseller               : {len(corrupt_samples):>5,}")
    print(f"    • Train içi birebir tekrarlar (çıkarılan)    : {len(intra_train_duplicates):>5,}")
    print(f"    • Eval içi birebir tekrarlar (çıkarılan)     : {len(intra_eval_duplicates):>5,}")
    print(f"    • Train-Eval ortak görseller (train'den sil) : {len(cross_split_leakage):>5,}")
    print(f"    • Etiket çelişkisi tespit edilen örnekler    : {len(label_conflicts):>5,}")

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
    print("  3) Kalan Temiz Görsel Sayıları (15 Sınıflı Eğitime Hazır)")
    print(LINE)
    print(f"    {'#':<3} {'Kategori':<18} {'clean_train':>12} {'clean_eval':>12} {'TOPLAM':>8}")
    print(f"    {'-'*3} {'-'*18} {'-'*12} {'-'*12} {'-'*8}")

    zero_count_classes = []
    for idx, cat in enumerate(ALL_15_CLASSES, start=1):
        t_cnt = clean_t_c.get(cat, 0)
        e_cnt = clean_e_c.get(cat, 0)
        tot = t_cnt + e_cnt
        if t_cnt == 0 or e_cnt == 0:
            zero_count_classes.append((cat, t_cnt, e_cnt))
        print(f"    {idx:<3} {cat:<18} {t_cnt:>12,} {e_cnt:>12,} {tot:>8,}")

    print(f"    {'-'*3} {'-'*18} {'-'*12} {'-'*12} {'-'*8}")
    print(
        f"    {'':<3} {'TOPLAM':<18} {len(clean_train):>12,} {len(clean_eval):>12,} "
        f"{len(clean_train) + len(clean_eval):>8,}"
    )

    # Sıfır örnek uyarısı
    if zero_count_classes:
        print(f"\n{LINE}")
        print("  ❌ KRİTİK UYARI: Sıfır Örnekli Kategoriler Tespit Edildi!")
        print(LINE)
        for cat, t_cnt, e_cnt in zero_count_classes:
            print(f"    ⚠ '{cat}' kategorisinde -> clean_train: {t_cnt}, clean_eval: {e_cnt}")
    else:
        print("\n    ✓ 15 kategorinin tamamında temiz eğitim ve doğrulama örnekleri mevcuttur.")

    # 4) Kaydedilen Dosyalar ve OOD Uyarısı
    print(f"\n{LINE}")
    print("  4) Kaydedilen Dosyalar ve Önemli Hatırlatma")
    print(LINE)
    print(f"    ✓ Yeni Eğitim Listesi   : {CLEAN_TRAIN_15_CSV} ({len(clean_train):,} satır)")
    print(f"    ✓ Yeni Doğrulama Listesi: {CLEAN_EVAL_15_CSV} ({len(clean_eval):,} satır)")
    if label_conflicts:
        print(f"    ⚠ Çelişki Listesi       : {LABEL_CONFLICTS_15_CSV} ({len(label_conflicts):,} satır)")
    print(f"    ✓ 4 Sınıflı Dosyalar    : {LEGACY_CLEAN_TRAIN_CSV} ve {LEGACY_CLEAN_EVAL_CSV} korundu (değiştirilmedi).")

    print("\n  📢 METODOLOJİK HATIRLATMA:")
    print("     Önceki 4 sınıflı modelde 'OOD' olarak kullanılan 11 yemek kategorisi,")
    print("     bu 15 sınıflı model için artık 'bilinen sınıflar' (In-Distribution) haline gelmiştir.")
    print("     Eski 4 sınıflı modelin OOD test metrikleri (MSP, Entropy, Energy vb. AUROC)")
    print("     yeni 15 sınıflı modelin OOD performansı olarak kabul edilemez.")
    print(f"{DOUBLE_LINE}\n")


# ── Giriş Noktası (Main) ──────────────────────────────────────────────────────


def main() -> None:
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — 15 Sınıflı Veri Seti Hazırlık ve Temizleme")
    print(DOUBLE_LINE)
    print(f"  Veri Seti        : {DATASET_NAME}")
    print(f"  Önbellek Dizini  : {CACHE_DIR}")
    print(f"  Hedef Sınıflar   : 15 Türk Yemeği ({', '.join(ALL_15_CLASSES[:5])} ...)")
    print(f"  İşlenen Bölümler : {', '.join(SPLITS_TO_PROCESS)}")
    print("  Güvenlik İlkesi  : 'test' bölümü asla açılmaz; orijinal görseller değiştirilmez.")

    # 1. Yalnızca 'train' ve 'eval' bölümlerini ayrı ayrı yükle ('test' yüklenmez)
    loaded_datasets = {}
    for split_name in SPLITS_TO_PROCESS:
        try:
            loaded_datasets[split_name] = load_dataset(
                DATASET_NAME,
                split=split_name,
                cache_dir=str(CACHE_DIR),
            )
        except Exception as exc:
            print(f"\n  ❌  '{split_name}' bölümü yüklenemedi: {exc}")
            sys.exit(1)

    # 2. Sınıf tanımlarının doğrulanması (features['label'].names)
    print(f"\n{LINE}")
    print("  1) Veri Seti Sınıf Tanımlarının Doğrulanması (15 Sınıf Denetimi)")
    print(LINE)
    split_label_names = verify_dataset_classes(loaded_datasets, TARGET_CATEGORIES)
    print(f"    ✓ 'train' ve 'eval' bölümlerindeki {len(ALL_15_CLASSES)} sınıf adı doğrulandı.")
    print(f"    ✓ Beklenen 15 kategori kümesiyle tam eşleşti: {', '.join(ALL_15_CLASSES[:5])} ...")

    # 3. Bölümleri tara (beklenmeyen etiket görülürse ValueError fırlatılır)
    records_by_split: dict[str, list[SampleRecord]] = {}
    for split_name in SPLITS_TO_PROCESS:
        ds = loaded_datasets[split_name]
        label_names = split_label_names[split_name]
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
    ) = clean_15class_dataset(train_records, eval_records)

    # CSV dosyalarını kaydet (orijinal 4 sınıflı dosyalar ezilmez)
    save_clean_csv(CLEAN_TRAIN_15_CSV, clean_train)
    save_clean_csv(CLEAN_EVAL_15_CSV, clean_eval)
    if label_conflicts:
        save_conflicts_csv(LABEL_CONFLICTS_15_CSV, label_conflicts)

    # Özet raporu yazdır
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
