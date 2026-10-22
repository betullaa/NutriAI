#!/usr/bin/env python3
"""
NutriAI — 25 Sınıflı Veri Seti Hazırlama ve Temizleme Scripti
==============================================================
Bu script, NutriAI modelini TurkishFoods-15'ten TurkishFoods-25 veri setine
genişletmek üzere 'train' ve 'eval' bölümlerini temizler ve hazırlar.

  Hedef 25 Kategori (15 ortak + 10 yeni):
    Ortak 15: biber_dolmasi, borek, cig_kofte, enginar, hamsi, hunkar_begendi,
              icli_kofte, ispanak, kebap, kisir, kuru_fasulye, lokum, manti,
              simit, yaprak_sarma
    Eklenen 10: asure, baklava, et_sote, gozleme, izmir_kofte, karniyarik,
                lahmacun, mucver, pirinc_pilavi, taze_fasulye

Veri Kaynakları:
  - Eğitim adayları    : yalnızca yunusserhat/TurkishFoods-25 train bölümü
  - Doğrulama adayları : yalnızca yunusserhat/TurkishFoods-25 eval bölümü
  - TurkishFoods-15 ve TurkishFoods-25 doğrudan birleştirilMEZ.

Temel Kurallar ve Güvenlik Önlemleri:
  1. Her bölüm split="train" / split="eval" parametresiyle AYRI AYRI yüklenir.
     DatasetDict yoluyla tüm bölümlerin yüklenmesi engellenir.
  2. Hugging Face Hub, açık split parametresine rağmen test Parquet dosyalarını
     önbelleğe indirebilir/oluşturabilir. Bu betik, Hugging Face API'sine
     split parametresini ileterek yalnızca ilgili bölümün örneklerini belleğe
     alır; test örnekleri hiçbir biçimde değerlendirilmez veya analiz edilmez.
     Tam izolasyon için alternatif olarak yalnızca ilgili Parquet dosyalarının
     URL'lerini doğrudan belirleyip yüklemek mümkündür; ancak API kararlılığı
     ve sürüm tutarlılığı açısından load_dataset(split=...) tercih edilir.
  3. Önceki veri temizleme adımlarıyla tam uyumlu RGB PNG normalizasyonu
     üzerinden SHA-256 hash özeti hesaplanır.
  4. ml/data/clean_eval_15.csv dosyasındaki SHA-256 değerleri koruma listesi
     olarak kullanılır. Bu hash'lere sahip görseller eğitim setinden çıkarılır
     (TF-15 eval → TF-25 train sızıntı önleme).
  5. TF-25 train ve eval bölümleri arasındaki birebir tekrarlar temizlenir:
     ortak görseller train'den çıkarılır, eval'de korunur.
  6. Denetim raporundaki 4 etiket çelişkisi (aynı SHA-256, farklı etiket)
     hem eğitim hem doğrulama listelerinden tamamen ayıklanır. Otomatik
     etiket düzeltmesi YAPILMAZ.
  7. Bozuk görseller raporlanır ve listelerden çıkarılır.
  8. Orijinal veri seti, görseller, 15 sınıflı model checkpoint'ler ve
     mevcut CSV dosyaları (clean_train_15.csv, clean_eval_15.csv vb.)
     değiştirilMEZ.

Çıktılar:
  - ml/data/clean_train_25.csv       (temiz eğitim listesi)
  - ml/data/clean_eval_25.csv        (temiz doğrulama listesi)
  - ml/data/label_conflicts_25.csv   (etiket çelişkileri, varsa)

Metodolojik Uyarı:
  15 sınıflı ve 25 sınıflı modellerin doğrulama başarıları, farklı veri
  kapsamlarına (sınıf sayısı, örnek sayısı, sınıf dağılımı) sahiptir.
  İki modelin doğrulama metrikleri doğrudan karşılaştırılMAMALIDIR.

Kullanım:
  python prepare_25class_dataset.py
"""

from collections import defaultdict
import csv
from dataclasses import dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

from datasets import Image as DatasetImage, load_dataset
from PIL import Image

# ── Yapılandırma ve Sabitler ──────────────────────────────────────────────────

DATASET_NAME = "yunusserhat/TurkishFoods-25"
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "hf_cache"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# Mevcut 15 sınıflı dosyalar (korunur, üzerine yazılmaz)
LEGACY_CLEAN_TRAIN_15_CSV = DATA_DIR / "clean_train_15.csv"
LEGACY_CLEAN_EVAL_15_CSV = DATA_DIR / "clean_eval_15.csv"

# Denetim raporu referansı
AUDIT_JSON = OUTPUT_DIR / "turkishfoods_25_audit.json"

# Koruma listesi: TF-15 eval hash'leri
PROTECTION_LIST_CSV = DATA_DIR / "clean_eval_15.csv"

# Yeni 25 sınıflı hedef dosyalar
CLEAN_TRAIN_25_CSV = DATA_DIR / "clean_train_25.csv"
CLEAN_EVAL_25_CSV = DATA_DIR / "clean_eval_25.csv"
LABEL_CONFLICTS_25_CSV = DATA_DIR / "label_conflicts_25.csv"

# Ortak 15 sınıf (TF-15 ile paylaşılan)
COMMON_15_CLASSES = sorted([
    "biber_dolmasi", "borek", "cig_kofte", "enginar", "hamsi",
    "hunkar_begendi", "icli_kofte", "ispanak", "kebap", "kisir",
    "kuru_fasulye", "lokum", "manti", "simit", "yaprak_sarma",
])

# TF-25'te eklenen 10 yeni sınıf
ADDED_10_CLASSES = sorted([
    "asure", "baklava", "et_sote", "gozleme", "izmir_kofte",
    "karniyarik", "lahmacun", "mucver", "pirinc_pilavi", "taze_fasulye",
])

# 25 sınıfın tamamı
ALL_25_CLASSES = sorted(COMMON_15_CLASSES + ADDED_10_CLASSES)
TARGET_CATEGORIES = set(ALL_25_CLASSES)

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


@dataclass
class ExclusionStats:
    """Hangi nedenle kaç görselin elendiğini izler."""
    corrupt: int = 0
    intra_train_dup: int = 0
    intra_eval_dup: int = 0
    cross_split_leak: int = 0          # TF-25 eval hash'i train'de de var
    tf15_eval_protection: int = 0      # TF-15 eval koruma listesi
    label_conflict: int = 0
    # Neden bazlı detaylar
    details: dict = field(default_factory=lambda: defaultdict(list))

    def to_dict(self) -> dict:
        return {
            "corrupt_images": self.corrupt,
            "intra_train_duplicates": self.intra_train_dup,
            "intra_eval_duplicates": self.intra_eval_dup,
            "cross_split_leakage_train_to_eval": self.cross_split_leak,
            "tf15_eval_protection_list_removals": self.tf15_eval_protection,
            "label_conflict_removals": self.label_conflict,
            "total_removed": (
                self.corrupt + self.intra_train_dup + self.intra_eval_dup
                + self.cross_split_leak + self.tf15_eval_protection
                + self.label_conflict
            ),
        }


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


# ── Koruma Listesi Yükleme ────────────────────────────────────────────────────


def load_protection_hashes(csv_path: Path) -> set[str]:
    """
    TF-15 eval temiz listesindeki SHA-256 hash'lerini koruma kümesi olarak döner.
    Bu hash'lere sahip görseller eğitim setinden çıkarılacaktır (leakage önleme).

    clean_eval_15.csv bulunamazsa, 'sha256' sütunu yoksa, hash'ler geçersizse
    veya koruma listesi boşsa açıklayıcı bir hata vererek programı durdurur.
    CSV başlık satırı veri kaydı olarak sayılmaz.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"❌ KORUMA LİSTESİ HATASI: Koruma dosyası bulunamadı: '{csv_path}'\n"
            f"   TF-15 eval sızıntı koruması zorunludur. Program durduruluyor."
        )

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "sha256" not in reader.fieldnames:
                raise ValueError(
                    f"❌ KORUMA LİSTESİ HATASI: '{csv_path}' dosyasında 'sha256' sütunu bulunamadı!\n"
                    f"   Mevcut sütunlar: {reader.fieldnames}"
                )

            total_records = 0
            hashes: set[str] = set()

            for row_idx, row in enumerate(reader, start=2):
                total_records += 1
                raw_sha = row.get("sha256")
                sha = (raw_sha or "").strip().lower()

                if not sha or len(sha) != 64 or not all(c in "0123456789abcdef" for c in sha):
                    raise ValueError(
                        f"❌ KORUMA LİSTESİ HATASI: '{csv_path}' dosyasında geçersiz SHA-256 hash tespit edildi!\n"
                        f"   Satır: {row_idx}, Değer: '{raw_sha}'"
                    )
                hashes.add(sha)
    except (FileNotFoundError, ValueError):
        raise
    except Exception as exc:
        raise RuntimeError(
            f"❌ KORUMA LİSTESİ HATASI: '{csv_path}' okunurken beklenmeyen hata: {exc}"
        )

    if total_records == 0 or len(hashes) == 0:
        raise ValueError(
            f"❌ KORUMA LİSTESİ HATASI: '{csv_path}' koruma listesi boş!\n"
            f"   Okunan kayıt: {total_records}, Benzersiz SHA-256: {len(hashes)}"
        )

    print(f"  ✓  Koruma listesi yüklendi: {csv_path}")
    print(f"     Okunan kayıt sayısı (başlık hariç) : {total_records:,}")
    print(f"     Benzersiz SHA-256 sayısı           : {len(hashes):,}")
    return hashes


# ── Denetim Raporu Referansı ──────────────────────────────────────────────────


def load_audit_conflict_hashes(audit_path: Path) -> set[str]:
    """
    Önceki denetim raporundaki etiket çelişkili görsellerin SHA-256 hash'lerini döner.
    Bu görseller hem eğitim hem doğrulama listelerinden çıkarılacaktır.

    turkishfoods_25_audit.json eksikse, okunamıyorsa, 'label_mismatch_details'
    alanı beklenen biçimde değilse veya tam olarak 4 çelişkili SHA-256 doğrulanmazsa
    hata vererek programı durdurur.
    """
    if not audit_path.is_file():
        raise FileNotFoundError(
            f"❌ DENETİM RAPORU HATASI: Denetim dosyası bulunamadı: '{audit_path}'\n"
            f"   Etiket çelişkisi doğrulaması zorunludur. Program durduruluyor."
        )

    try:
        with open(audit_path, "r", encoding="utf-8") as f:
            audit = json.load(f)
    except Exception as exc:
        raise ValueError(
            f"❌ DENETİM RAPORU HATASI: '{audit_path}' dosyası okunamadı veya JSON geçersiz: {exc}"
        )

    if not isinstance(audit, dict):
        raise ValueError(
            f"❌ DENETİM RAPORU HATASI: '{audit_path}' kök nesnesi sözlük (dict) olmalıdır!"
        )

    if "label_mismatch_details" not in audit:
        raise ValueError(
            f"❌ DENETİM RAPORU HATASI: '{audit_path}' dosyasında 'label_mismatch_details' alanı bulunamadı!"
        )

    mismatch_details = audit["label_mismatch_details"]
    if not isinstance(mismatch_details, list):
        raise ValueError(
            f"❌ DENETİM RAPORU HATASI: 'label_mismatch_details' alanı bir liste olmalıdır!"
        )

    conflict_hashes: set[str] = set()
    for idx, item in enumerate(mismatch_details):
        if not isinstance(item, dict):
            raise ValueError(
                f"❌ DENETİM RAPORU HATASI: 'label_mismatch_details' elemanı #{idx} sözlük olmalıdır!"
            )
        raw_sha = item.get("sha256")
        sha = (raw_sha or "").strip().lower()
        if not sha or len(sha) != 64 or not all(c in "0123456789abcdef" for c in sha):
            raise ValueError(
                f"❌ DENETİM RAPORU HATASI: 'label_mismatch_details' #{idx} geçersiz SHA-256 içeriyor: '{raw_sha}'"
            )
        conflict_hashes.add(sha)

    # Denetimde tespit edilen tam 4 çelişkili SHA-256 doğrulaması
    EXPECTED_CONFLICTS = 4
    if len(conflict_hashes) != EXPECTED_CONFLICTS:
        raise ValueError(
            f"❌ DENETİM RAPORU HATASI: Denetim raporunda beklenen {EXPECTED_CONFLICTS} "
            f"çelişkili SHA-256 hash yerine {len(conflict_hashes)} adet bulundu!\n"
            f"   Bulunan hash'ler: {sorted(conflict_hashes)}"
        )

    print(f"  ✓  Denetim raporu okundu ve doğrulandı: {audit_path}")
    print(f"     Doğrulanan çelişkili SHA-256 sayısı: {len(conflict_hashes)} (beklenen: {EXPECTED_CONFLICTS})")
    return conflict_hashes


# ── Sınıf Doğrulama Fonksiyonu ───────────────────────────────────────────────


def verify_dataset_classes(
    split_datasets: dict[str, object],
    expected_classes: set[str],
) -> dict[str, list[str]]:
    """
    Hugging Face 'train' ve 'eval' bölümlerindeki sınıf adlarını doğrular:
      - features['label'].names mevcut ve dolu olmalıdır.
      - Sınıf adları expected_classes (ALL_25_CLASSES) ile küme olarak örtüşmelidir.
      - 'train' ve 'eval' bölümlerinin sınıf listeleri birbirinin aynısı olmalıdır.
    Uyuşmazlık durumunda açıklayıcı ValueError verir.
    """
    split_label_names = {}

    for split_name, ds in split_datasets.items():
        if not hasattr(ds, "features") or "label" not in ds.features:
            raise ValueError(
                f"❌ HATA: '{split_name}' bölümünde 'label' özelliği bulunamadı!"
            )

        feat = ds.features["label"]
        if not hasattr(feat, "names") or not feat.names:
            raise ValueError(
                f"❌ HATA: '{split_name}' bölümündeki 'label' özelliğinde "
                f"sınıf adları (.names) tanımlı değil!"
            )

        actual_classes = list(feat.names)
        actual_set = set(actual_classes)

        missing_classes = expected_classes - actual_set
        unexpected_classes = actual_set - expected_classes

        if missing_classes or unexpected_classes:
            err_msg = [
                f"❌ SINIF TANIMI HATASI: '{split_name}' bölümündeki sınıflar "
                f"beklenen 25 sınıfla uyuşmuyor!"
            ]
            if missing_classes:
                err_msg.append(
                    f"   Eksik kategoriler ({len(missing_classes)}): "
                    f"{sorted(missing_classes)}"
                )
            if unexpected_classes:
                err_msg.append(
                    f"   Beklenmeyen kategoriler ({len(unexpected_classes)}): "
                    f"{sorted(unexpected_classes)}"
                )
            raise ValueError("\n".join(err_msg))

        split_label_names[split_name] = actual_classes

    # train ve eval arasında liste ve sıra karşılaştırması
    train_names = split_label_names.get("train")
    eval_names = split_label_names.get("eval")

    if (
        train_names is not None
        and eval_names is not None
        and train_names != eval_names
    ):
        raise ValueError(
            f"❌ BÖLÜMLER ARASI SINIF UYUŞMAZLIĞI:\n"
            f"   'train' ve 'eval' bölümlerinin sınıf isimleri/sıraları farklı!\n"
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
    """Bölümdeki tüm 25 kategoriye ait örnekleri tarar ve SHA-256 özetlerini üretir."""
    print(f"\n  🔍  '{split_name}' bölümü taranıyor ({len(dataset):,} toplam örnek)...")

    dataset = dataset.cast_column("image", DatasetImage(decode=False))
    records: list[SampleRecord] = []

    for idx, example in enumerate(dataset):
        label_str = _resolve_label(example, label_names)

        # 25 sınıf dışındaki beklenmeyen etiketleri denetle
        if label_str not in TARGET_CATEGORIES:
            raise ValueError(
                f"❌ BEKLENMEYEN ETİKET: '{split_name}' bölümünde indeks {idx} için "
                f"geçersiz kategori tespit edildi: '{label_str}'.\n"
                f"Beklenen 25 sınıf: {sorted(TARGET_CATEGORIES)}"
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

        if (idx + 1) % 500 == 0:
            print(f"      …{idx + 1:,}/{len(dataset):,} işlendi")

    print(f"      25 kategoriye uyan örnek sayısı: {len(records):,}")
    return records


# ── Temizleme ve Ayıklama Mantığı ─────────────────────────────────────────────


def clean_25class_dataset(
    train_records: list[SampleRecord],
    eval_records: list[SampleRecord],
    tf15_eval_hashes: set[str],
    known_conflict_hashes: set[str],
) -> tuple[
    list[SampleRecord],   # clean_train
    list[SampleRecord],   # clean_eval
    list[SampleRecord],   # label_conflicts
    ExclusionStats,       # istatistikler
]:
    """
    25 sınıf için kopyaları, sızıntıları ve etiket çelişkilerini ayıklar.

    Eleme sırası (train için):
      1. Bozuk görseller çıkarılır.
      2. Bilinen etiket çelişkileri (denetim raporundan) çıkarılır.
      3. Çalışma zamanında tespit edilen yeni etiket çelişkileri çıkarılır.
      4. TF-15 eval koruma listesindeki hash'ler train'den çıkarılır.
      5. TF-25 eval hash'leri train'den çıkarılır (cross-split leakage).
      6. Train içi tekrarlardan yalnızca ilk kopya korunur.

    Eleme sırası (eval için):
      1. Bozuk görseller çıkarılır.
      2. Etiket çelişkileri çıkarılır.
      3. Eval içi tekrarlardan yalnızca ilk kopya korunur.
    """
    stats = ExclusionStats()
    all_records = train_records + eval_records

    # ── 1) Bozuk görselleri ayır ─────────────────────────────────────────
    corrupt_samples = [r for r in all_records if r.is_corrupt or not r.sha256]
    stats.corrupt = len(corrupt_samples)
    valid_records = [r for r in all_records if not r.is_corrupt and r.sha256]

    # ── 2) SHA-256 → kayıtlar haritası ───────────────────────────────────
    hash_to_records: dict[str, list[SampleRecord]] = defaultdict(list)
    for r in valid_records:
        hash_to_records[r.sha256].append(r)

    # ── 3) Etiket çelişkisi tespiti ──────────────────────────────────────
    #    a) Denetim raporundan bilinen çelişkiler
    #    b) Çalışma zamanında TF-25 içinde yeni tespit edilen çelişkiler
    conflicting_hashes: set[str] = set(known_conflict_hashes)
    label_conflicts: list[SampleRecord] = []

    for h, recs in hash_to_records.items():
        distinct_labels = {r.label for r in recs}
        if len(distinct_labels) > 1:
            conflicting_hashes.add(h)

    # Çelişkili kayıtları topla
    for h in conflicting_hashes:
        if h in hash_to_records:
            label_conflicts.extend(hash_to_records[h])

    stats.label_conflict = len(label_conflicts)

    # ── 4) Eval hash kümesini topla (cross-split leakage için) ───────────
    eval_hashes: set[str] = {
        r.sha256
        for r in eval_records
        if not r.is_corrupt and r.sha256 and r.sha256 not in conflicting_hashes
    }

    # ── 5) Birleşik koruma kümesi ────────────────────────────────────────
    #    TF-15 eval hash'leri + TF-25 eval hash'leri = train'den çıkarılacak
    protection_hashes = tf15_eval_hashes | eval_hashes

    # ── 6) Train listesini filtrele ──────────────────────────────────────
    clean_train: list[SampleRecord] = []
    seen_train_hashes: set[str] = set()

    for r in train_records:
        if r.is_corrupt or not r.sha256:
            continue

        # Etiket çelişkisi varsa dahil etme
        if r.sha256 in conflicting_hashes:
            continue

        # TF-15 eval koruma listesi kontrolü
        if r.sha256 in tf15_eval_hashes:
            stats.tf15_eval_protection += 1
            continue

        # TF-25 eval ile çakışma kontrolü (data leakage önleme)
        if r.sha256 in eval_hashes:
            stats.cross_split_leak += 1
            continue

        # Train içi kopya kontrolü: yalnızca ilk kopyayı tut
        if r.sha256 in seen_train_hashes:
            stats.intra_train_dup += 1
            continue

        seen_train_hashes.add(r.sha256)
        clean_train.append(r)

    # ── 7) Eval listesini filtrele ───────────────────────────────────────
    clean_eval: list[SampleRecord] = []
    seen_eval_hashes: set[str] = set()

    for r in eval_records:
        if r.is_corrupt or not r.sha256:
            continue
        if r.sha256 in conflicting_hashes:
            continue

        # Eval içi kopya kontrolü: yalnızca ilk kopyayı tut
        if r.sha256 in seen_eval_hashes:
            stats.intra_eval_dup += 1
            continue

        seen_eval_hashes.add(r.sha256)
        clean_eval.append(r)

    return clean_train, clean_eval, label_conflicts, stats


# ── SHA-256 Ayrıklık Doğrulaması ─────────────────────────────────────────────


def verify_disjointness(
    clean_train: list[SampleRecord],
    clean_eval: list[SampleRecord],
    protection_hashes: set[str] | None = None,
) -> bool:
    """
    Temiz eğitim ve doğrulama kümelerinin SHA-256 bazında tamamen ayrık
    olduğunu doğrular:
      1) Yeni clean_train ile yeni clean_eval arasında ortak hash olmadığını doğrular.
      2) Yeni clean_train ile eski clean_eval_15.csv koruma hash'leri arasında ortak hash olmadığını doğrular.
    Tek bir ortak SHA-256 bile tespit edilirse açıklayıcı hata verir ve programı durdurur.
    """
    train_hashes = {r.sha256 for r in clean_train if r.sha256}
    eval_hashes = {r.sha256 for r in clean_eval if r.sha256}

    # 1. clean_train ∩ clean_eval kontrolü
    overlap_eval = train_hashes & eval_hashes
    if overlap_eval:
        err_msg = (
            f"❌ KRİTİK AYRIKLIK HATASI: clean_train ve clean_eval arasında "
            f"{len(overlap_eval)} ortak SHA-256 hash tespit edildi!"
        )
        print(f"\n  {err_msg}")
        for h in sorted(overlap_eval)[:10]:
            print(f"     Ortak SHA-256 …{h[:16]}")
        if len(overlap_eval) > 10:
            print(f"     … ve {len(overlap_eval) - 10} hash daha.")
        raise RuntimeError(err_msg)

    # 2. clean_train ∩ clean_eval_15 (eski koruma listesi) kontrolü
    if protection_hashes:
        overlap_protection = train_hashes & protection_hashes
        if overlap_protection:
            err_msg = (
                f"❌ KRİTİK VERİ SIZINTISI HATASI: clean_train ile eski clean_eval_15.csv "
                f"koruma listesi arasında {len(overlap_protection)} ortak SHA-256 tespit edildi!"
            )
            print(f"\n  {err_msg}")
            for h in sorted(overlap_protection)[:10]:
                print(f"     Sızan SHA-256 …{h[:16]}")
            if len(overlap_protection) > 10:
                print(f"     … ve {len(overlap_protection) - 10} hash daha.")
            raise RuntimeError(err_msg)

    prot_count = len(protection_hashes) if protection_hashes else 0
    print(f"\n  ✅ SHA-256 Ayrıklık Doğrulandı (Tüm Kümeler Tam Ayrık):")
    print(f"     • clean_train ({len(train_hashes):,}) ∩ clean_eval ({len(eval_hashes):,}) = ∅")
    if protection_hashes:
        print(f"     • clean_train ({len(train_hashes):,}) ∩ clean_eval_15 koruma ({prot_count:,}) = ∅")
    return True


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
    label_conflicts: list[SampleRecord],
    stats: ExclusionStats,
) -> None:
    """25 sınıf temizleme sonuçlarını özet tablo olarak konsola yazdırır."""
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — 25 Sınıflı Veri Seti Temizleme Raporu")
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
    print("  1) Başlangıç Görsel Sayıları (TurkishFoods-25)")
    print(LINE)
    print(f"    {'#':<3} {'Kategori':<20} {'Grup':<8} {'train':>8} {'eval':>8} {'TOPLAM':>8}")
    print(f"    {'-'*3} {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

    for idx, cat in enumerate(ALL_25_CLASSES, start=1):
        t_cnt = train_c.get(cat, 0)
        e_cnt = eval_c.get(cat, 0)
        group = "ortak" if cat in COMMON_15_CLASSES else "yeni"
        print(f"    {idx:<3} {cat:<20} {group:<8} {t_cnt:>8,} {e_cnt:>8,} {t_cnt + e_cnt:>8,}")

    print(f"    {'-'*3} {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    print(
        f"    {'':<3} {'TOPLAM':<20} {'':<8} {len(train_records):>8,} "
        f"{len(eval_records):>8,} {len(train_records) + len(eval_records):>8,}"
    )

    # 2) Eleme Detayları
    print(f"\n{LINE}")
    print("  2) Temizleme ve Ayıklama Detayları")
    print(LINE)
    print(f"    • Bozuk / okunamayan görseller                 : {stats.corrupt:>5,}")
    print(f"    • Train içi birebir tekrarlar (çıkarılan)      : {stats.intra_train_dup:>5,}")
    print(f"    • Eval içi birebir tekrarlar (çıkarılan)       : {stats.intra_eval_dup:>5,}")
    print(f"    • Train↔Eval çakışma (train'den çıkarılan)     : {stats.cross_split_leak:>5,}")
    print(f"    • TF-15 eval koruma listesi (train'den çıkar.) : {stats.tf15_eval_protection:>5,}")
    print(f"    • Etiket çelişkisi (her iki listeden çıkar.)   : {stats.label_conflict:>5,}")
    total_removed = (
        stats.corrupt + stats.intra_train_dup + stats.intra_eval_dup
        + stats.cross_split_leak + stats.tf15_eval_protection
        + stats.label_conflict
    )
    print(f"    {'─' * 52}")
    print(f"    • TOPLAM elenen                                : {total_removed:>5,}")

    if label_conflicts:
        print(f"\n    ⚠  Çelişkili Görseller (farklı etiketli aynı hash'ler):")
        conflicts_by_hash: dict[str, list[SampleRecord]] = defaultdict(list)
        for r in label_conflicts:
            conflicts_by_hash[r.sha256].append(r)
        for h, recs in conflicts_by_hash.items():
            desc = ", ".join(f"{r.split}[{r.original_index}]={r.label}" for r in recs)
            print(f"       SHA-256 …{h[:16]} → {desc}")

    # 3) Kalan Temiz Veri Sayıları
    print(f"\n{LINE}")
    print("  3) Kalan Temiz Görsel Sayıları (25 Sınıflı Eğitime Hazır)")
    print(LINE)
    print(f"    {'#':<3} {'Kategori':<20} {'Grup':<8} {'clean_train':>12} {'clean_eval':>12} {'TOPLAM':>8}")
    print(f"    {'-'*3} {'-'*20} {'-'*8} {'-'*12} {'-'*12} {'-'*8}")

    zero_count_classes = []
    for idx, cat in enumerate(ALL_25_CLASSES, start=1):
        t_cnt = clean_t_c.get(cat, 0)
        e_cnt = clean_e_c.get(cat, 0)
        tot = t_cnt + e_cnt
        group = "ortak" if cat in COMMON_15_CLASSES else "yeni"
        if t_cnt == 0 or e_cnt == 0:
            zero_count_classes.append((cat, t_cnt, e_cnt))
        print(f"    {idx:<3} {cat:<20} {group:<8} {t_cnt:>12,} {e_cnt:>12,} {tot:>8,}")

    print(f"    {'-'*3} {'-'*20} {'-'*8} {'-'*12} {'-'*12} {'-'*8}")
    print(
        f"    {'':<3} {'TOPLAM':<20} {'':<8} {len(clean_train):>12,} "
        f"{len(clean_eval):>12,} {len(clean_train) + len(clean_eval):>8,}"
    )

    # Sıfır örnek uyarısı
    if zero_count_classes:
        print(f"\n{LINE}")
        print("  ❌ KRİTİK UYARI: Sıfır Örnekli Kategoriler Tespit Edildi!")
        print(LINE)
        for cat, t_cnt, e_cnt in zero_count_classes:
            print(f"    ⚠ '{cat}' → clean_train: {t_cnt}, clean_eval: {e_cnt}")
    else:
        print(
            "\n    ✓ 25 kategorinin tamamında temiz eğitim ve "
            "doğrulama örnekleri mevcuttur."
        )

    # 4) Kaydedilen Dosyalar
    print(f"\n{LINE}")
    print("  4) Kaydedilen Dosyalar")
    print(LINE)
    print(f"    ✓ Yeni Eğitim Listesi   : {CLEAN_TRAIN_25_CSV} ({len(clean_train):,} satır)")
    print(f"    ✓ Yeni Doğrulama Listesi: {CLEAN_EVAL_25_CSV} ({len(clean_eval):,} satır)")
    if label_conflicts:
        print(
            f"    ⚠ Çelişki Listesi       : {LABEL_CONFLICTS_25_CSV} "
            f"({len(label_conflicts):,} satır)"
        )
    print(
        f"    ✓ 15 Sınıflı Dosyalar   : {LEGACY_CLEAN_TRAIN_15_CSV.name} ve "
        f"{LEGACY_CLEAN_EVAL_15_CSV.name} korundu (değiştirilmedi)."
    )

    # 5) Metodolojik Uyarı
    print(f"\n{LINE}")
    print("  5) Metodolojik Uyarılar")
    print(LINE)
    print("  📢 ÖNEMLİ:")
    print("     15 sınıflı ve 25 sınıflı modellerin doğrulama başarıları farklı veri")
    print("     kapsamlarına (sınıf sayısı, örnek sayısı, sınıf dağılımı) sahiptir.")
    print("     İki modelin doğrulama metrikleri DOĞRUDAN KARŞILAŞTIRILMAMALIDIR.")
    print()
    print("  📢 TEST BÖLÜMLERİ HAKKINDA:")
    print("     Hugging Face Hub, split parametresine rağmen test Parquet dosyalarını")
    print("     önbelleğe indirebilir. Bu betik yalnızca train/eval bölümlerini belleğe")
    print("     alır; test örnekleri hiçbir biçimde değerlendirilmez veya işlenmez.")
    print(f"{DOUBLE_LINE}\n")


# ── JSON Raporu ──────────────────────────────────────────────────────────────


def save_preparation_report(
    clean_train: list[SampleRecord],
    clean_eval: list[SampleRecord],
    label_conflicts: list[SampleRecord],
    stats: ExclusionStats,
    elapsed: float,
    output_path: Path,
    protection_hashes: set[str] | None = None,
) -> None:
    """Hazırlama sonuçlarını JSON raporu olarak kaydeder."""

    def _cat_counts(recs: list[SampleRecord]) -> dict[str, int]:
        c: dict[str, int] = defaultdict(int)
        for r in recs:
            c[r.label] += 1
        return dict(c)

    prot_set = protection_hashes or set()
    train_hashes = {r.sha256 for r in clean_train if r.sha256}
    eval_hashes = {r.sha256 for r in clean_eval if r.sha256}

    report = {
        "preparation_name": "NutriAI 25 Sınıflı Veri Seti Hazırlama",
        "dataset": DATASET_NAME,
        "splits_processed": SPLITS_TO_PROCESS,
        "elapsed_seconds": round(elapsed, 1),
        "class_structure": {
            "total_classes": len(ALL_25_CLASSES),
            "common_15": COMMON_15_CLASSES,
            "added_10": ADDED_10_CLASSES,
        },
        "exclusion_summary": stats.to_dict(),
        "clean_train_count": len(clean_train),
        "clean_eval_count": len(clean_eval),
        "clean_train_per_class": _cat_counts(clean_train),
        "clean_eval_per_class": _cat_counts(clean_eval),
        "label_conflict_count": len(label_conflicts),
        "sha256_disjoint_new_splits": len(train_hashes & eval_hashes) == 0,
        "sha256_disjoint_legacy_eval_protection": len(train_hashes & prot_set) == 0,
        "sha256_disjoint": (
            len(train_hashes & eval_hashes) == 0 and len(train_hashes & prot_set) == 0
        ),
        "note_methodology": (
            "15 sınıflı ve 25 sınıflı modellerin doğrulama başarıları farklı "
            "veri kapsamlarına sahiptir. Doğrudan karşılaştırılmamalıdır."
        ),
        "note_test_split": (
            "Hugging Face Hub, split parametresine rağmen test Parquet dosyalarını "
            "önbelleğe indirebilir. Bu betik yalnızca train/eval bölümlerini "
            "belleğe alır; test örnekleri hiçbir biçimde işlenmemiştir."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"  📄 JSON raporu kaydedildi: {output_path}")


# ── Giriş Noktası (Main) ──────────────────────────────────────────────────────


def main() -> None:
    start_time = time.time()

    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — 25 Sınıflı Veri Seti Hazırlık ve Temizleme")
    print(DOUBLE_LINE)
    print(f"  Veri Seti        : {DATASET_NAME}")
    print(f"  Önbellek Dizini  : {CACHE_DIR}")
    print(f"  Hedef Sınıflar   : {len(ALL_25_CLASSES)} (15 ortak + 10 yeni)")
    print(f"  İşlenen Bölümler : {', '.join(SPLITS_TO_PROCESS)}")
    print("  Güvenlik İlkesi  : 'test' bölümü asla açılmaz; mevcut dosyalar değiştirilmez.")

    # ── 0) Koruma listeleri ve denetim raporunu yükle ─────────────────────
    print(f"\n{LINE}")
    print("  0) Koruma Listeleri ve Denetim Referansları")
    print(LINE)

    tf15_eval_hashes = load_protection_hashes(PROTECTION_LIST_CSV)
    known_conflict_hashes = load_audit_conflict_hashes(AUDIT_JSON)

    # ── 1) Veri setini yükle (split bazlı, test HARİÇ) ──────────────────
    #    Her bölüm ayrı ayrı split= parametresiyle yüklenir.
    #    Hugging Face Hub'ın test Parquet dosyalarını dolaylı olarak
    #    önbelleğe indirip indirmediği kontrol edilemez; ancak belleğe
    #    yalnızca ilgili split'in örnekleri alınır.
    print(f"\n{LINE}")
    print("  1) Veri Seti Yükleniyor (split bazlı, test HARİÇ)")
    print(LINE)

    loaded_datasets: dict[str, object] = {}
    for split_name in SPLITS_TO_PROCESS:
        try:
            loaded_datasets[split_name] = load_dataset(
                DATASET_NAME,
                split=split_name,
                cache_dir=str(CACHE_DIR),
            )
            n = len(loaded_datasets[split_name])
            print(f"  ✓  {DATASET_NAME} / {split_name} yüklendi ({n:,} örnek)")
        except Exception as exc:
            print(
                f"\n  ❌  '{split_name}' bölümü yüklenemedi: {exc}\n"
                f"      Bu bölüm hazırlık için zorunludur. Program durduruluyor."
            )
            sys.exit(1)

    # ── 2) Sınıf tanımlarının doğrulanması ───────────────────────────────
    print(f"\n{LINE}")
    print("  2) Veri Seti Sınıf Tanımlarının Doğrulanması (25 Sınıf)")
    print(LINE)

    split_label_names = verify_dataset_classes(loaded_datasets, TARGET_CATEGORIES)
    print(f"    ✓ 'train' ve 'eval' bölümlerindeki {len(ALL_25_CLASSES)} sınıf adı doğrulandı.")
    print(f"    ✓ Ortak 15 sınıf: {', '.join(COMMON_15_CLASSES[:5])} …")
    print(f"    ✓ Eklenen 10 sınıf: {', '.join(ADDED_10_CLASSES[:5])} …")

    # ── 3) Bölümleri tara ────────────────────────────────────────────────
    print(f"\n{LINE}")
    print("  3) SHA-256 Hash Taraması")
    print(LINE)

    records_by_split: dict[str, list[SampleRecord]] = {}
    for split_name in SPLITS_TO_PROCESS:
        ds = loaded_datasets[split_name]
        label_names = split_label_names[split_name]
        records_by_split[split_name] = scan_split(ds, split_name, label_names)

    train_records = records_by_split["train"]
    eval_records = records_by_split["eval"]

    # ── 4) Temizleme ve ayıklama ─────────────────────────────────────────
    print(f"\n{LINE}")
    print("  4) Temizleme ve Ayıklama")
    print(LINE)

    clean_train, clean_eval, label_conflicts, stats = clean_25class_dataset(
        train_records=train_records,
        eval_records=eval_records,
        tf15_eval_hashes=tf15_eval_hashes,
        known_conflict_hashes=known_conflict_hashes,
    )

    # ── 5) SHA-256 ayrıklık doğrulaması ──────────────────────────────────
    print(f"\n{LINE}")
    print("  5) SHA-256 Ayrıklık Doğrulaması (Yeni Eval & Eski Eval Koruma)")
    print(LINE)

    try:
        is_disjoint = verify_disjointness(
            clean_train=clean_train,
            clean_eval=clean_eval,
            protection_hashes=tf15_eval_hashes,
        )
    except Exception as exc:
        print(f"\n  ❌ Program CSV kayıt aşamasına geçmeden durduruldu: {exc}")
        sys.exit(1)

    if not is_disjoint:
        print("  ❌ KRİTİK: Eğitim ve doğrulama kümeleri ayrık değil!")
        print("     CSV dosyaları kaydedilmeden program durduruluyor.")
        sys.exit(1)

    # ── 6) CSV dosyalarını kaydet ────────────────────────────────────────
    print(f"\n{LINE}")
    print("  6) Dosyalar Kaydediliyor")
    print(LINE)

    save_clean_csv(CLEAN_TRAIN_25_CSV, clean_train)
    print(f"  ✓ {CLEAN_TRAIN_25_CSV} ({len(clean_train):,} satır)")

    save_clean_csv(CLEAN_EVAL_25_CSV, clean_eval)
    print(f"  ✓ {CLEAN_EVAL_25_CSV} ({len(clean_eval):,} satır)")

    if label_conflicts:
        save_conflicts_csv(LABEL_CONFLICTS_25_CSV, label_conflicts)
        print(f"  ⚠ {LABEL_CONFLICTS_25_CSV} ({len(label_conflicts):,} satır)")

    # ── 7) JSON raporu kaydet ────────────────────────────────────────────
    elapsed = time.time() - start_time
    json_report_path = OUTPUT_DIR / "prepare_25class_report.json"
    save_preparation_report(
        clean_train=clean_train,
        clean_eval=clean_eval,
        label_conflicts=label_conflicts,
        stats=stats,
        elapsed=elapsed,
        output_path=json_report_path,
        protection_hashes=tf15_eval_hashes,
    )

    # ── 8) Mevcut dosya bütünlüğü kontrolü ──────────────────────────────
    print(f"\n{LINE}")
    print("  Mevcut Dosya Bütünlüğü")
    print(LINE)
    for legacy in [LEGACY_CLEAN_TRAIN_15_CSV, LEGACY_CLEAN_EVAL_15_CSV]:
        if legacy.is_file():
            print(f"  ✓ {legacy.name} mevcut ve değiştirilmedi.")
        else:
            print(f"  ⚠ {legacy.name} bulunamadı (bu dosya bu betik tarafından oluşturulmaz).")

    # ── 9) Özet raporu yazdır ────────────────────────────────────────────
    print_summary_report(
        train_records=train_records,
        eval_records=eval_records,
        clean_train=clean_train,
        clean_eval=clean_eval,
        label_conflicts=label_conflicts,
        stats=stats,
    )

    print(f"  Toplam süre: {elapsed:.1f} saniye\n")


if __name__ == "__main__":
    main()
