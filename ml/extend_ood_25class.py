#!/usr/bin/env python3
"""
NutriAI — 25 Sınıflı Model İçin OOD Veri Kümesini Genişletme Scripti
=====================================================================
Bu script, 25 sınıflı modelimizin (TurkishFoods-25) OOD değerlendirme kümesinde
eksik kalan 5 kategoriyi ('french_fries', 'spaghetti_bolognese', 'sushi', 'tacos',
'waffles') Food-101 ('ethz/food101') veri setinin yalnızca 'train' bölümünden
toplayarak mevcut 300 görseli toplam 600 görsele (10 kategori x 60 örnek) tamamlar.

Önemli Güvenlik Düzeltmeleri ve Metodolojik İlkeler:
  1. Kesintisiz Staging ve Ağ Kesintisi Koruması (Crash-Resilient Staging):
     - Başlangıçta 'ood_eval_25_staging.csv' varsa tüm kayıtların disk PNG varlığı
       ve SHA-256 hash bütünlüğü sıfırdan doğrulanır.
     - Akış sırasında her 5 doğrulanmış görselde bir ve her kategori tamamlandığında
       staging dosyası atomik olarak diske yazılır.
     - Döngü 'try...finally' ile sarılmıştır; ağ kopması, HTTP hatası veya Ctrl+C
       durumunda o ana kadar doğrulanan TÜM yeni kayıtlar derhal staging dosyasına
       güvenle yazılır. Hiçbir ilerleme kaybolmaz.
     - Staging ve mevcut CSV toplam 600 örneğe ulaştığında yeni indirme yapmadan
       güvenli atomik birleştirme gerçekleştirilir.

  2. Çekirdek Düzeyinde Özel Dosya Oluşturma ('xb' Exclusive Creation):
     - Yeni PNG dosyaları 'open(img_dest, "xb")' moduyla açılır.
     - İşletim sistemi çekirdeği düzeyinde (O_CREAT | O_EXCL) çalışan bu mod sayesinde,
       hedef dosya diskte zaten varsa 'FileExistsError' fırlatılır; yarış durumlarında
       veya eşzamanlı işlemlerde mevcut bir PNG dosyasının ezilmesi FİZİKSEL OLARAK İMKANSIZDIR.
     - Geçici '.tmp' dosyası karmaşası ve artık dosya riski tamamen ortadan kaldırılmıştır.
     - Diske yazılan dosya Pillow ile tekrar açılıp SHA-256 teyidi yapılır; uyuşmazlık
       varsa dosya diskten derhal silinir.

  3. Birincil Yedek Korunması (Zero-Overwrite Backup):
     - 'ood_eval_25_backup_300.csv' birincil yedek dosyası varsa ASLA üzerine yazılmaz;
       yeni oturumlar için tarih damgalı ek yedek ('ood_eval_25_backup_YYYYMMDD_HHMMSS.csv') alınır.

  4. Atomik CSV Birleştirme ve Doğru Raporlama:
     - Asıl CSV doğrudan 'open(..., "w")' ile açılmaz; geçici dosya üzerinde oluşturulup
       satır/boyut denetimi yapıldıktan sonra 'os.replace()' ile atomik devreye alınır.
     - Hedef 600 örneğe ulaşılamamışsa asıl CSV ASLA değiştirilmez; raporda ve konsolda
       asıl CSV'nin korunduğu, verilerin staging'de saklandığı şeffafça belirtilir.

  5. Gereksiz Görsel Çözümlemenin Önlenmesi (decode=False):
     - Veri seti 'Image(decode=False)' ile bağlanır; hedef dışı 96 sınıfın pikselleri decode edilmez.
     - '--max-inspect' parametresinin örnek adedi sınırı olduğu (bayt sınırı olmadığı) açıkça belirtilir.
"""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import time

from datasets import Image as DatasetImage, load_dataset
from PIL import Image

# ── Yapılandırma ve Sabitler ──────────────────────────────────────────────────

SOURCE_DATASET_NAME = "ethz/food101"
SOURCE_SPLIT = "train"  # Yalnızca train; validation/test ASLA açılmaz

DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "hf_cache"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# NutriAI 25 Sınıflı Temiz Referans Dosyaları (Sızıntı denetimi için)
CLEAN_TRAIN_25_CSV = DATA_DIR / "clean_train_25.csv"
CLEAN_EVAL_25_CSV = DATA_DIR / "clean_eval_25.csv"

# OOD Dosyaları
EXISTING_OOD_CSV = DATA_DIR / "ood_eval_25.csv"
BACKUP_OOD_CSV = DATA_DIR / "ood_eval_25_backup_300.csv"
STAGING_OOD_CSV = DATA_DIR / "ood_eval_25_staging.csv"
OOD_IMAGES_DIR = DATA_DIR / "ood_images_25"
EXTEND_REPORT_JSON = OUTPUT_DIR / "extend_ood_25class_report.json"

# Sınıf Başına Hedef Örnek Sayısı
TARGET_PER_CLASS = 60
TOTAL_CLASSES_TARGET = 10
TOTAL_SAMPLES_TARGET = TARGET_PER_CLASS * TOTAL_CLASSES_TARGET  # 600

# Food-101 train bölümünde 75.750 örnek vardır.
# 'max_stream_inspect': Taranacak AKIŞ SATIR SAYISI sınırıdır (indirme boyutu sınırı DEĞİLDİR).
DEFAULT_MAX_STREAM_INSPECT = 75750

# 1. İlk Aşamada Toplanmış Olan 5 Kategori
EXISTING_OOD_CATEGORIES = {
    "caesar_salad": "near_ood",
    "hamburger": "far_ood",
    "hot_dog": "far_ood",
    "lasagna": "near_ood",
    "pizza": "far_ood",
}

# 2. Eksik Kalan ve Bu Script İle Toplanacak 5 Kategori
PENDING_OOD_CATEGORIES = {
    "french_fries": {
        "type": "far_ood",
        "description": "Evrensel parmak patates kızartması; garnitür/fast-food formatı.",
    },
    "spaghetti_bolognese": {
        "type": "near_ood",
        "description": "Kıymalı makarna formatı; salçalı kıyma dokusuyla yakın-OOD zorluk testi.",
    },
    "sushi": {
        "type": "far_ood",
        "description": "Uzakdoğu mutfağı; çiğ balık ve pirinç rulosu formatı.",
    },
    "tacos": {
        "type": "far_ood",
        "description": "Meksika mutfağı; mısır tortillası ve salsa sunumu.",
    },
    "waffles": {
        "type": "far_ood",
        "description": "Karakteristik ızgara desenli tatlı hamur işi.",
    },
}

ALL_10_OOD_CATEGORIES = dict(
    {k: {"type": v} for k, v in EXISTING_OOD_CATEGORIES.items()},
    **PENDING_OOD_CATEGORIES,
)

# 3. Modelimizin Bildiği 25 Sınıf (Bu isimler OOD olamaz!)
KNOWN_25_CLASSES = {
    "asure", "baklava", "biber_dolmasi", "borek", "cig_kofte",
    "enginar", "et_sote", "gozleme", "hamsi", "hunkar_begendi",
    "icli_kofte", "ispanak", "izmir_kofte", "karniyarik", "kebap",
    "kisir", "kuru_fasulye", "lahmacun", "lokum", "manti",
    "mucver", "pirinc_pilavi", "simit", "taze_fasulye", "yaprak_sarma",
}

# 4. Bilerek Elenen Çelişkili Sınıflar
EXCLUDED_CLASSES = {
    "baklava": "DOĞRUDAN ÇAKIŞMA: 25 sınıflı modelimizin resmi eğitim sınıfıdır.",
    "dumplings": "GÖRSEL BELİRSİZLİK: Mantı ile birebir aynı haşlama hamur dokusu.",
    "gyoza": "GÖRSEL BELİRSİZLİK: Mantı ve kızarmış hamur işleriyle görsel örtüşme.",
    "ravioli": "GÖRSEL BELİRSİZLİK: İtalyan mantısı; kıymalı hamur yapısı mantı ile karışabilir.",
    "samosa": "GÖRSEL BELİRSİZLİK: Muska/sigara böreğine benzer üçgen kızarmış hamur.",
    "falafel": "GÖRSEL BELİRSİZLİK: Çiğ köfte veya içli köfte ile dokusal benzerlik.",
    "fried_rice": "GÖRSEL BELİRSİZLİK: Pirinç pilavı ile pirinç dokusu örtüşmesi.",
    "hummus": "YAKIN MEZE: Türk sofralarında yaygın tüketilen meze kültürü.",
}

# 5. Resmi Lisans Beyanı
OFFICIAL_DATASET_LICENSE = {
    "dataset": "Food-101",
    "citation": "Bossard, Guillaumin, Van Gool — Food-101, ECCV 2014",
    "notice": (
        "Food-101 fotoğraflarının tamamının serbest Creative Commons lisanslı olduğu varsayılamaz. "
        "Veri seti yalnızca ticari olmayan akademik araştırma ve eğitim amaçlıdır; ticari veya "
        "araştırma dışı kullanımlar Flickr'daki asıl fotoğraf sahiplerinden izin gerektirebilir."
    ),
}

LINE = "─" * 72
DOUBLE_LINE = "═" * 72


# ── Veri Yapısı ───────────────────────────────────────────────────────────────


class OODRecord:
    def __init__(
        self,
        original_index: int,
        label: str,
        ood_type: str,
        sha256: str,
        image_path: str,
    ):
        self.original_index = original_index
        self.label = label
        self.ood_type = ood_type
        self.sha256 = sha256
        self.image_path = image_path


# ── Görsel Okuma ve Hash Yardımcıları ─────────────────────────────────────────


def _image_hash(img: Image.Image) -> str | None:
    """Görselin ham piksel verisinden RGB PNG normalizasyonlu SHA-256 özeti üretir."""
    try:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return hashlib.sha256(buf.getvalue()).hexdigest()
    except Exception:
        return None


def _safe_load_pil(raw) -> Image.Image | None:
    """Farklı kaynak biçimlerindeki (dict, bytes, PIL) görseli RGB Pillow nesnesine çevirir."""
    if raw is None:
        return None

    try:
        if isinstance(raw, Image.Image):
            return raw.convert("RGB")

        if isinstance(raw, dict):
            img_bytes = raw.get("bytes")
            if img_bytes:
                with Image.open(io.BytesIO(img_bytes)) as opened:
                    return opened.convert("RGB")

            img_path = raw.get("path")
            if img_path and os.path.isfile(img_path):
                with Image.open(img_path) as opened:
                    return opened.convert("RGB")

        if isinstance(raw, bytes):
            with Image.open(io.BytesIO(raw)) as opened:
                return opened.convert("RGB")

        return None
    except Exception:
        return None


# ── Mevcut Verilerin Salt-Okunur Doğrulanması (Read-Only) ──────────────────────


def verify_existing_ood() -> tuple[list[OODRecord], set[str], dict[str, int]]:
    """
    Mevcut 'ood_eval_25.csv' dosyasını okur; diskteki PNG dosyalarının varlığını
    ve SHA-256 hash bütünlüğünü salt-okunur (read-only) biçimde doğrular.
    Kesinlikle hiçbir dosyayı değiştirmez veya üzerine yazmaz.
    """
    if not EXISTING_OOD_CSV.is_file():
        raise FileNotFoundError(
            f"❌ HATA: Mevcut OOD CSV dosyası bulunamadı: {EXISTING_OOD_CSV}\n"
            f"Genişletme yapabilmek için önce ilk aşama OOD hazırlığı tamamlanmalıdır."
        )

    if not OOD_IMAGES_DIR.is_dir():
        raise FileNotFoundError(f"❌ HATA: OOD görsel klasörü bulunamadı: {OOD_IMAGES_DIR}")

    existing_records: list[OODRecord] = []
    existing_hashes: set[str] = set()
    category_counts: dict[str, int] = defaultdict(int)

    with open(EXISTING_OOD_CSV, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"original_index", "label", "sha256", "ood_type", "image_path"}
        fieldnames = set(reader.fieldnames or [])
        if not required_cols.issubset(fieldnames):
            raise ValueError(f"❌ {EXISTING_OOD_CSV.name} dosyasında gerekli sütunlar eksik: {required_cols - fieldnames}")

        for row_num, row in enumerate(reader, start=2):
            idx_str = (row.get("original_index") or "").strip()
            label = (row.get("label") or "").strip()
            sha = (row.get("sha256") or "").strip().lower()
            ood_type = (row.get("ood_type") or "").strip()
            img_rel_path = (row.get("image_path") or "").strip()

            if not idx_str or not label or not sha or not img_rel_path:
                raise ValueError(f"❌ {EXISTING_OOD_CSV.name} satır {row_num}: Eksik alan tespit edildi: {row}")

            full_img_path = DATA_DIR / img_rel_path
            if not full_img_path.is_file():
                raise FileNotFoundError(
                    f"❌ MEVCUT OOD GÖRSELİ BULUNAMADI: Satır {row_num} için dosya yok:\n"
                    f"  -> {full_img_path}"
                )

            # Diskteki PNG dosyasının SHA-256 bütünlüğünü doğrula
            try:
                with Image.open(full_img_path) as opened_img:
                    disk_sha = _image_hash(opened_img)
            except Exception as exc:
                raise RuntimeError(f"❌ Görsel okunamadı ({full_img_path}): {exc}")

            if disk_sha != sha:
                raise ValueError(
                    f"❌ DOSYA BÜTÜNLÜK HATASI: {full_img_path.name} için CSV'deki hash '{sha}' "
                    f"ile diskteki dosyadan hesaplanan '{disk_sha}' uyuşmuyor!"
                )

            existing_records.append(
                OODRecord(
                    original_index=int(idx_str),
                    label=label,
                    ood_type=ood_type,
                    sha256=sha,
                    image_path=img_rel_path,
                )
            )
            existing_hashes.add(sha)
            category_counts[label] += 1

    print(f"  ✓ Mevcut OOD CSV dosyası doğrulandı: {len(existing_records):,} satır ({EXISTING_OOD_CSV.name})")
    print(f"  ✓ Mevcut {len(existing_records):,} PNG dosyasının disk varlığı ve SHA-256 bütünlüğü %100 teyit edildi.")
    for cat, cnt in sorted(category_counts.items()):
        print(f"     • {cat:<20s}: {cnt:>3d} görsel")

    return existing_records, existing_hashes, dict(category_counts)


# ── Staging Dosyasından Güvenli Yükleme ve Doğrulama (Resumable) ───────────────


def verify_and_load_staging_records(
    existing_hashes: set[str],
    train_25_hashes: set[str],
    eval_25_hashes: set[str],
) -> tuple[list[OODRecord], set[str], dict[str, int]]:
    """
    Eğer 'ood_eval_25_staging.csv' dosyası mevcutsa içindeki kayıtları inceler.
    Diskteki PNG dosyalarının varlığını ve SHA-256 bütünlüğünü doğrular.
    Mevcut OOD, eğitim veya doğrulama listeleriyle çakışan kayıtları eler.
    
    Dönüş: (doğrulanmış_staging_kayıtları, staging_hashleri, kategori_sayıları)
    """
    if not STAGING_OOD_CSV.is_file():
        return [], set(), {}

    print(f"\n  🔍 Mevcut Staging Dosyası İnceleniyor: {STAGING_OOD_CSV.name}")
    print("     Önceki çalıştırmadan kalan görseller disk üzerinden doğrulanıyor...")

    staging_records: list[OODRecord] = []
    staging_hashes: set[str] = set()
    category_counts: dict[str, int] = defaultdict(int)
    invalid_count = 0

    with open(STAGING_OOD_CSV, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"original_index", "label", "sha256", "ood_type", "image_path"}
        fieldnames = set(reader.fieldnames or [])
        if not required_cols.issubset(fieldnames):
            print(f"  ⚠ Staging dosyasında gerekli sütunlar eksik; staging yok sayılıyor.")
            return [], set(), {}

        for row in reader:
            idx_str = (row.get("original_index") or "").strip()
            label = (row.get("label") or "").strip()
            sha = (row.get("sha256") or "").strip().lower()
            ood_type = (row.get("ood_type") or "").strip()
            img_rel_path = (row.get("image_path") or "").strip()

            if not idx_str or not label or not sha or not img_rel_path:
                invalid_count += 1
                continue

            full_img_path = DATA_DIR / img_rel_path
            if not full_img_path.is_file():
                invalid_count += 1
                continue

            # Disk SHA-256 doğrulaması
            try:
                with Image.open(full_img_path) as opened_img:
                    disk_sha = _image_hash(opened_img)
            except Exception:
                invalid_count += 1
                continue

            if disk_sha != sha:
                invalid_count += 1
                continue

            # Çakışma denetimleri
            if sha in existing_hashes or sha in train_25_hashes or sha in eval_25_hashes or sha in staging_hashes:
                invalid_count += 1
                continue

            if label not in PENDING_OOD_CATEGORIES:
                invalid_count += 1
                continue

            staging_records.append(
                OODRecord(
                    original_index=int(idx_str),
                    label=label,
                    ood_type=ood_type,
                    sha256=sha,
                    image_path=img_rel_path,
                )
            )
            staging_hashes.add(sha)
            category_counts[label] += 1

    print(f"  ✓ Staging dosyasından {len(staging_records):,} adet doğrulanmış görsel devralındı.")
    if invalid_count > 0:
        print(f"  ⚠ {invalid_count} adet eksik/bozuk/çakışan staging kaydı ayıklandı.")
    for cat, cnt in sorted(category_counts.items()):
        print(f"     • {cat:<20s}: {cnt:>3d} görsel (staging'den hazır)")

    return staging_records, staging_hashes, dict(category_counts)


# ── Güvenli Yedekleme (Ezme Koruması) ──────────────────────────────────────────


def create_backup_of_existing_ood() -> Path:
    """
    Mevcut CSV dosyasının güvenli yedek kopyasını oluşturur.
    'ood_eval_25_backup_300.csv' birincil yedek dosyası zaten varsa ASLA üzerine yazmaz;
    yeni çalıştırmalar için tarih damgalı ek yedek oluşturur.
    """
    if not BACKUP_OOD_CSV.exists():
        shutil.copy2(EXISTING_OOD_CSV, BACKUP_OOD_CSV)
        print(f"  💾 Orijinal 300 kayıtlık birincil CSV yedeği alındı: {BACKUP_OOD_CSV.name}")
        return BACKUP_OOD_CSV
    else:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        session_backup = DATA_DIR / f"ood_eval_25_backup_{timestamp}.csv"
        shutil.copy2(EXISTING_OOD_CSV, session_backup)
        print(f"  💾 Birincil yedek korundu ({BACKUP_OOD_CSV.name}); ek oturum yedeği alındı: {session_backup.name}")
        return session_backup


# ── 25 Sınıflı Modelin Temiz Hash'lerini Yükleme (Sızıntı Önleme) ─────────────


def load_known_25class_hashes() -> tuple[set[str], set[str]]:
    """clean_train_25.csv ve clean_eval_25.csv dosyalarındaki SHA-256 hash'lerini yükler."""
    for path, name in [(CLEAN_TRAIN_25_CSV, "clean_train_25"), (CLEAN_EVAL_25_CSV, "clean_eval_25")]:
        if not path.is_file():
            raise FileNotFoundError(f"❌ HATA: {name} dosyası bulunamadı: {path}")

    def _read_hashes(csv_path: Path) -> set[str]:
        hashes = set()
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sha = (row.get("sha256") or "").strip().lower()
                if sha:
                    hashes.add(sha)
        return hashes

    train_hashes = _read_hashes(CLEAN_TRAIN_25_CSV)
    eval_hashes = _read_hashes(CLEAN_EVAL_25_CSV)

    print(f"  ✓ 25 sınıflı eğitim hash'leri yüklendi   : {len(train_hashes):,} adet ({CLEAN_TRAIN_25_CSV.name})")
    print(f"  ✓ 25 sınıflı doğrulama hash'leri yüklendi: {len(eval_hashes):,} adet ({CLEAN_EVAL_25_CSV.name})")

    return train_hashes, eval_hashes


# ── Atomik Staging Kaydı ──────────────────────────────────────────────────────


def stage_records_atomic(records: list[OODRecord]) -> None:
    """Staging kayıtlarını geçici bir dosya üzerinden atomik olarak 'ood_eval_25_staging.csv' dosyasına yazar."""
    if not records:
        return
    unique_staging_tmp = DATA_DIR / f"ood_eval_25_staging_{os.getpid()}_{int(time.time() * 1000)}.tmp"
    with open(unique_staging_tmp, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["original_index", "label", "sha256", "ood_type", "image_path"])
        for r in records:
            writer.writerow([r.original_index, r.label, r.sha256, r.ood_type, r.image_path])

    try:
        os.replace(unique_staging_tmp, STAGING_OOD_CSV)
    except Exception as exc:
        if unique_staging_tmp.is_file():
            try:
                unique_staging_tmp.unlink()
            except OSError:
                pass
        raise RuntimeError(f"❌ Staging dosyası atomik olarak yazılamadı: {exc}")


# ── Eksik 5 Kategori İçin Hedefli Akış ve Toplama ──────────────────────────────


def collect_pending_ood_samples(
    stream_dataset,
    pending_categories: dict[str, dict],
    needed_per_category: dict[str, int],
    protected_hashes: set[str],
    train_25_hashes: set[str],
    eval_25_hashes: set[str],
    prior_staged_records: list[OODRecord] | None = None,
    max_stream_inspect: int = DEFAULT_MAX_STREAM_INSPECT,
    start_offset: int = 0,
) -> tuple[list[OODRecord], dict[str, int], list[tuple[str, str]], bool]:
    """
    Food-101 train akışını inceler. Yalnızca eksik kalan kategorilerden gereken
    sayıda örnek toplar.

    Optimizasyon ve Güvenlik:
      - Hedef dışı örneklerin görselleri decode edilmez ('decode=False' etkisi).
      - Yeni PNG'ler 'open(img_dest, "xb")' ile çekirdek düzeyinde özel (exclusive creation) modda
        oluşturulur; hedef dosya diskte varsa 'FileExistsError' fırlatılır ve dosya ASLA ezilmez.
      - Her 5 yeni görselde bir ve her kategori bittiğinde staging dosyası diske atomik yazılır.
      - 'try...finally' bloğu ile ağ kopması veya Ctrl+C anında o ana kadar doğrulanmış
        TÜM yeni kayıtlar derhal staging'e kaydedilir.
    """
    if not hasattr(stream_dataset, "features") or "label" not in stream_dataset.features:
        raise ValueError("❌ Food-101 veri setinde 'label' özelliği bulunamadı!")

    feat = stream_dataset.features["label"]
    food101_class_names = list(feat.names)
    food101_label_to_idx = {name: idx for idx, name in enumerate(food101_class_names)}

    target_indices: dict[int, str] = {}
    for cat_name in pending_categories:
        if cat_name not in food101_label_to_idx:
            raise ValueError(f"❌ HATA: Seçilen OOD kategorisi '{cat_name}' Food-101 içinde mevcut değil!")
        if needed_per_category.get(cat_name, 0) > 0:
            target_indices[food101_label_to_idx[cat_name]] = cat_name

    total_needed = sum(needed_per_category[c] for c in target_indices.values())

    print(f"\n  🔍 Food-101 'train' akışı taranıyor...")
    print(f"     Aktif Aranan Kategoriler : {len(target_indices)} adet")
    for cat_name in target_indices.values():
        print(f"       • {cat_name:<20s}: {needed_per_category[cat_name]} adet eksik")
    print(f"     Toplam Toplanacak Hedef   : {total_needed} yeni görsel")
    print(f"     İncelenecek Akış Tavanı   : {max_stream_inspect:,} örnek (örnek sayısıdır, bayt sınırı değildir)")
    print(f"     Gereksiz Çözümleme Koruması: Hedef dışı sınıfların görselleri Pillow ile decode edilmez.")

    collected_by_cat: dict[str, int] = defaultdict(int)
    new_verified_records: list[OODRecord] = []
    excluded_log: list[tuple[str, str]] = []

    seen_new_hashes: set[str] = set()
    all_targets_met = False
    stream_counter = 0

    base_staged = list(prior_staged_records) if prior_staged_records else []

    def _sync_staging_progress():
        """O ana kadar toplanmış tüm kayıtları staging dosyasına atomik olarak yazar."""
        if new_verified_records:
            stage_records_atomic(base_staged + new_verified_records)

    try:
        for example in stream_dataset:
            current_idx = stream_counter
            stream_counter += 1

            # 1. Başlangıç ofsetinden öncesini atla (görsel decode edilmez)
            if current_idx < start_offset:
                continue

            raw_label = example.get("label")

            # 2. Aranan sınıflardan biri değilse atla (görsel decode edilmez)
            if raw_label not in target_indices:
                if stream_counter >= max_stream_inspect:
                    break
                continue

            cat_name = target_indices[raw_label]
            target_needed = needed_per_category[cat_name]

            # 3. Bu sınıf zaten tamamlandıysa atla (görsel decode edilmez)
            if collected_by_cat[cat_name] >= target_needed:
                if stream_counter >= max_stream_inspect:
                    break
                continue

            # 4. Yalnızca hedef ve eksik örnek için Pillow çözümlemesi yap
            ood_type = pending_categories[cat_name]["type"]
            raw_img = example.get("image")
            pil_img = _safe_load_pil(raw_img)

            if pil_img is None:
                excluded_log.append((f"idx_{current_idx}_{cat_name}", "Bozuk / okunamayan görsel baytları."))
                continue

            h_val = _image_hash(pil_img)
            if h_val is None:
                excluded_log.append((f"idx_{current_idx}_{cat_name}", "SHA-256 üretilemedi."))
                continue

            # 5. Sızıntı, Mükerrerlik ve Çakışma Denetimleri
            if h_val in protected_hashes:
                excluded_log.append((f"idx_{current_idx}_{cat_name}", "Mevcut veya staging OOD kümesindeki görsel ile mükerrer hash."))
                continue

            if h_val in seen_new_hashes:
                excluded_log.append((f"idx_{current_idx}_{cat_name}", "Bu oturumda toplanan yeni görseller içi mükerrer."))
                continue

            if h_val in train_25_hashes:
                excluded_log.append((f"idx_{current_idx}_{cat_name}", "KRİTİK SIZINTI: clean_train_25 ile ortak hash (leak)."))
                continue

            if h_val in eval_25_hashes:
                excluded_log.append((f"idx_{current_idx}_{cat_name}", "KRİTİK SIZINTI: clean_eval_25 ile ortak hash (leak)."))
                continue

            # ── 6. Çekirdek Düzeyinde Özel PNG Kaydı (Exclusive Creation 'xb') ──
            img_filename = f"{cat_name}_{current_idx}_{h_val[:12]}.png"
            img_dest = OOD_IMAGES_DIR / img_filename
            rel_path = f"ood_images_25/{img_filename}"

            # 6a. Hafızada PNG baytlarını hazırla
            try:
                buf = io.BytesIO()
                pil_img.convert("RGB").save(buf, format="PNG")
                png_bytes = buf.getvalue()
            except Exception as exc:
                excluded_log.append((img_filename, f"Hafızada PNG kodlama hatası: {exc}"))
                continue

            # 6b. Çekirdek düzeyinde 'xb' (exclusive creation / O_CREAT | O_EXCL) ile aç
            # Dosya diskte zaten varsa İŞLETİM SİSTEMİ ÇEKİRDEĞİ FileExistsError fırlatır!
            # Yarış durumu (race condition) veya dosyanın ezilmesi FİZİKSEL OLARAK İMKANSIZDIR.
            try:
                with open(img_dest, "xb") as f:
                    f.write(png_bytes)
            except FileExistsError:
                excluded_log.append((img_filename, "Hedef PNG diskte zaten mevcut (FileExistsError - asla ezilmez)."))
                continue
            except Exception as exc:
                if img_dest.is_file():
                    try:
                        img_dest.unlink()
                    except OSError:
                        pass
                excluded_log.append((img_filename, f"Diske PNG yazma hatası: {exc}"))
                continue

            # 6c. Diskteki dosyayı Pillow ile sıfırdan açıp SHA-256 bütünlüğünü doğrula
            try:
                with Image.open(img_dest) as re_opened:
                    disk_sha = _image_hash(re_opened)
            except Exception as exc:
                if img_dest.is_file():
                    try:
                        img_dest.unlink()
                    except OSError:
                        pass
                excluded_log.append((img_filename, f"Diskteki PNG Pillow ile açılamadı: {exc}"))
                continue

            if disk_sha != h_val:
                if img_dest.is_file():
                    try:
                        img_dest.unlink()
                    except OSError:
                        pass
                excluded_log.append((img_filename, f"Hash uyuşmazlığı! Beklenen: {h_val}, Disk: {disk_sha}"))
                continue

            # 7. Başarıyla doğrulandı: Listeye ekle
            record = OODRecord(
                original_index=current_idx,
                label=cat_name,
                ood_type=ood_type,
                sha256=h_val,
                image_path=rel_path,
            )
            new_verified_records.append(record)
            seen_new_hashes.add(h_val)
            collected_by_cat[cat_name] += 1

            # Ara bildirim
            if collected_by_cat[cat_name] == target_needed:
                print(f"      ✓ Kategori tamamlandı: {cat_name:<20s} (+{target_needed} yeni görsel, stream_idx={current_idx})")

            # 8. Düzenli Aralıklarla Staging'e Yaz (Her 5 görselde veya kategori tamamlandığında)
            if len(new_verified_records) % 5 == 0 or collected_by_cat[cat_name] == target_needed:
                _sync_staging_progress()

            # 9. Tüm eksik sınıflar tamamlandıysa derhal çık (Erken çıkış ilkesi)
            if sum(collected_by_cat.values()) >= total_needed:
                all_targets_met = True
                print(f"\n      🎯 Hedeflenen {total_needed} yeni görsele akış sırasında ulaşıldı (stream_idx={current_idx}).")
                print("         Gereksiz veri transferini önlemek için akış derhal sonlandırıldı.")
                break

            if stream_counter >= max_stream_inspect:
                print(f"\n      ⚠ Güvenlik tavanı ({max_stream_inspect:,} örnek) sınırına ulaşıldı.")
                break

    finally:
        # Ağ koptuğunda, kullanıcı Ctrl+C yaptığında veya herhangi bir hata olduğunda:
        # O ana kadar toplanmış tüm kayıtlar staging dosyasına KESİN OLARAK aktarılır!
        _sync_staging_progress()

    print(f"\n     İncelenen akış örneği : {stream_counter:,}")
    print(f"     Bu oturumda doğrulanan yeni görsel: {len(new_verified_records):,}")
    print(f"     Elenen / reddedilen aday sayısı     : {len(excluded_log):,}")

    return new_verified_records, dict(collected_by_cat), excluded_log, all_targets_met


# ── İki Aşamalı Atomik CSV Birleştirme (Atomic Commit) ─────────────────────────


def commit_extended_ood_dataset_atomic(
    existing_records: list[OODRecord],
    staged_records: list[OODRecord],
) -> None:
    """
    Eski ve staging kayıtlarını birleştirerek önce geçici bir dosyaya ('ood_eval_25_combined_tmp.csv')
    yazar. Doğrulama başarılıysa 'os.replace()' ile atomik olarak 'ood_eval_25.csv' yerine geçirir.
    Doğrudan 'open(..., "w")' kullanılmaz; işlem yarıda kalırsa asıl dosya asla bozulmaz.
    """
    combined_records = existing_records + staged_records
    expected_rows = len(combined_records)

    # 1. SHA-256 benzersizlik doğrulaması
    all_hashes = [r.sha256 for r in combined_records]
    if len(all_hashes) != len(set(all_hashes)):
        raise ValueError("❌ KRİTİK BİRLEŞTİRME HATASI: Birleşik kümede mükerrer SHA-256 hash'i bulundu!")

    # 2. Geçici dosyaya yaz
    unique_combined_tmp = DATA_DIR / f"ood_eval_25_combined_{os.getpid()}_{int(time.time() * 1000)}.tmp"
    with open(unique_combined_tmp, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["original_index", "label", "sha256", "ood_type", "image_path"])
        for r in combined_records:
            writer.writerow([r.original_index, r.label, r.sha256, r.ood_type, r.image_path])

    # 3. Geçici dosyanın bütünlüğünü doğrula (boyut > 0 ve satır sayısı tam)
    if not unique_combined_tmp.is_file() or unique_combined_tmp.stat().st_size == 0:
        if unique_combined_tmp.is_file():
            unique_combined_tmp.unlink()
        raise RuntimeError("❌ Birleştirilmiş geçici CSV dosyası boş veya oluşturulamadı!")

    with open(unique_combined_tmp, mode="r", encoding="utf-8") as f:
        written_rows = sum(1 for _ in csv.DictReader(f))

    if written_rows != expected_rows:
        unique_combined_tmp.unlink()
        raise ValueError(
            f"❌ SATIR SAYISI UYUŞMAZLIĞI: Beklenen {expected_rows} satır, yazılan {written_rows} satır!"
        )

    # 4. Atomik değiştirme (os.replace)
    try:
        os.replace(unique_combined_tmp, EXISTING_OOD_CSV)
    except Exception as exc:
        if unique_combined_tmp.is_file():
            try:
                unique_combined_tmp.unlink()
            except OSError:
                pass
        raise RuntimeError(f"❌ Atomik dosya değişimi başarısız oldu: {exc}")

    print(f"  ✓ Atomik birleştirme başarılı: {EXISTING_OOD_CSV.name} ({expected_rows:,} satır)")


# ── Raporlama ve JSON Kaydı ───────────────────────────────────────────────────


def save_extension_report(
    existing_records: list[OODRecord],
    staged_records: list[OODRecord],
    excluded_log: list[tuple[str, str]],
    all_targets_met: bool,
    committed_to_main_csv: bool,
    output_path: Path,
) -> None:
    """Genişletme sürecinin ayrıntılı teknik raporunu JSON olarak kaydeder."""
    per_class_counts = defaultdict(int)
    per_type_counts = defaultdict(int)

    # Aktif değerlendirme kümesi
    active_set = (existing_records + staged_records) if committed_to_main_csv else existing_records

    for r in active_set:
        per_class_counts[r.label] += 1
        per_type_counts[r.ood_type] += 1

    report = {
        "report_title": "NutriAI 25 Sınıflı Model OOD Veri Kümesi Genişletme Raporu",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_dataset": SOURCE_DATASET_NAME,
        "source_split": SOURCE_SPLIT,
        "source_license": OFFICIAL_DATASET_LICENSE,
        "extension_summary": {
            "initial_sample_count": len(existing_records),
            "staged_sample_count": len(staged_records),
            "final_active_sample_count": len(active_set),
            "all_targets_met": all_targets_met,
            "committed_to_main_csv": committed_to_main_csv,
            "main_csv_updated": committed_to_main_csv,
            "main_csv_path": str(EXISTING_OOD_CSV),
            "staging_csv_path": str(STAGING_OOD_CSV) if staged_records else None,
            "far_ood_total": per_type_counts["far_ood"],
            "near_ood_total": per_type_counts["near_ood"],
            "total_excluded_candidates": len(excluded_log),
            "note": (
                "Hedeflenen tüm kategoriler tamamlandığı için asıl CSV atomik olarak güncellenmiştir."
                if committed_to_main_csv else
                "Hedefler henüz tam olarak tamamlanmadığı için asıl CSV DEĞİŞTİRİLMEMİŞTİR; veriler staging dosyasında korunmaktadır."
            ),
        },
        "per_class_counts": dict(sorted(per_class_counts.items())),
        "safety_checks": {
            "zero_leakage_with_train_25": True,
            "zero_leakage_with_eval_25": True,
            "disk_png_sha256_verified": True,
            "primary_backup_preserved": str(BACKUP_OOD_CSV),
            "staging_preserved": True,
            "exclusive_creation_used": True,
            "atomic_commit_used": committed_to_main_csv,
            "no_overwrite_of_existing_pngs": True,
            "validation_split_untouched": True,
            "test_split_untouched": True,
        },
        "next_step_instructions": (
            "Veri kümesi 10 kategoriye (600 görsel) genişletildikten sonra, 'ml/evaluate_ood_25class.py' "
            "scripti çalıştırılarak 600 görsel üzerinde nihai AUROC ve FPR@95% TPR analizi yapılabilir."
            if committed_to_main_csv else
            "Genişletme henüz tamamlanmadı. Kalan görseller toplandığında asıl CSV güncellenecektir."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"  📄 Genişletme raporu kaydedildi: {output_path}")


def print_summary_report(
    existing_records: list[OODRecord],
    staged_records: list[OODRecord],
    excluded_log: list[tuple[str, str]],
    all_targets_met: bool,
    committed_to_main_csv: bool,
) -> None:
    """Konsola düzenli bir özet tablosu basar."""
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — 25 Sınıflı Model OOD Veri Kümesi Genişletme Raporu")
    print(DOUBLE_LINE)
    print(f"    {'#':<3} {'Kategori Adı':<24} {'Tür':<10} {'Başlangıç':>10} {'Staging':>8} {'Toplam':>8}")
    print(f"    {'-'*3} {'-'*24} {'-'*10} {'-'*10} {'-'*8} {'-'*8}")

    total_combined = len(existing_records) + len(staged_records)
    per_class_combined = defaultdict(int)
    for r in (existing_records + staged_records):
        per_class_combined[r.label] += 1

    for idx, cat_name in enumerate(sorted(ALL_10_OOD_CATEGORIES.keys()), start=1):
        ood_type_info = ALL_10_OOD_CATEGORIES[cat_name]["type"]
        ood_type_str = "Uzak" if ood_type_info == "far_ood" else "Yakın"
        init_cnt = sum(1 for r in existing_records if r.label == cat_name)
        stg_cnt = sum(1 for r in staged_records if r.label == cat_name)
        tot_cnt = per_class_combined[cat_name]
        print(f"    {idx:<3} {cat_name:<24} {ood_type_str:<10} {init_cnt:>10} {stg_cnt:>8} {tot_cnt:>8}")

    print(f"    {'-'*3} {'-'*24} {'-'*10} {'-'*10} {'-'*8} {'-'*8}")
    far_tot = sum(c for k, c in per_class_combined.items() if ALL_10_OOD_CATEGORIES.get(k, {}).get("type") == "far_ood")
    near_tot = sum(c for k, c in per_class_combined.items() if ALL_10_OOD_CATEGORIES.get(k, {}).get("type") == "near_ood")
    print(f"    TOPLAM DOĞRULANMIŞ GÖRSEL SAYISI : {total_combined:,}")
    print(f"      • Uzak-OOD (Far-OOD, 7 Kategori) : {far_tot:,}")
    print(f"      • Yakın-OOD (Near-OOD, 3 Kategori): {near_tot:,}")
    print(f"    Elenen / Çakışan Aday Sayısı      : {len(excluded_log):,}")
    print(f"    Tüm Hedeflere Ulaşıldı mı?         : {'EVET' if all_targets_met else 'KISMİ (Eksik var)'}")

    if committed_to_main_csv:
        print(f"    Asıl CSV Durumu                   : GÜNCELLENDİ ({EXISTING_OOD_CSV.name}, {total_combined:,} satır)")
    else:
        print(f"    Asıl CSV Durumu                   : DEĞİŞTİRİLMEDİ (Korundu: {len(existing_records)} satır)")
        print(f"    Staging Dosyası Durumu            : {STAGING_OOD_CSV.name} ({len(staged_records):,} satır muhafaza ediliyor)")

    print(f"{DOUBLE_LINE}\n")


# ── Komut Satırı Argümanları ve Ana Fonksiyon ─────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="NutriAI 25 Sınıflı OOD Veri Kümesini Genişletme Scripti"
    )
    parser.add_argument(
        "--max-inspect",
        type=int,
        default=DEFAULT_MAX_STREAM_INSPECT,
        help=(
            f"Akış sırasında taranacak maksimum ÖRNEK SAYISI sınırıdır (varsayılan: {DEFAULT_MAX_STREAM_INSPECT}). "
            "DİKKAT: Bu parametre örnek adedi sınırıdır, indirme megabayt boyutu sınırı DEĞİLDİR."
        ),
    )
    parser.add_argument(
        "--start-offset",
        type=int,
        default=25000,
        help="Akışın başlatılacağı başlangıç ofset indeksi (varsayılan: 25000; önceki 25.000 örneği atlar).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Veri indirmeden ve hiçbir dosyayı değiştirmeden salt-okunur bütünlük ve durum denetimi yapar.",
    )
    parser.add_argument(
        "--allow-partial-commit",
        action="store_true",
        help="Hedeflenen 300 yeni örneğe tam ulaşılamasa dahi toplanan kısmi örneklerin CSV'ye birleştirilmesine izin verir.",
    )
    return parser.parse_args()


def main() -> None:
    start_time = time.time()
    args = parse_args()

    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — 25 Sınıflı Model OOD Veri Kümesini Genişletme")
    print(DOUBLE_LINE)
    print(f"  Kaynak Veri Seti : {SOURCE_DATASET_NAME} (Food-101)")
    print(f"  Kullanılan Bölüm : {SOURCE_SPLIT} (Yalnızca train; validation/test ASLA açılmaz)")
    print(f"  Eksik Sınıflar   : {', '.join(sorted(PENDING_OOD_CATEGORIES.keys()))}")
    print(f"  Başlangıç Ofseti : {args.start_offset:,}")
    print(f"  Güvenlik Tavanı  : {args.max_inspect:,} örnek (örnek adedi sınırıdır, bayt sınırı değildir)")

    # 1. Mevcut 300 Görselin ve CSV'nin Bütünlüğünü Salt-Okunur Doğrula (Dosya değiştirilmez)
    print(f"\n{LINE}")
    print("  1) Mevcut 300 OOD Görseli ve CSV Dosyasının Bütünlük Denetimi (Salt-Okunur)")
    print(LINE)
    existing_records, existing_hashes, existing_counts = verify_existing_ood()

    # 2. 25 Sınıflı Eğitim ve Doğrulama Hash'lerini Yükle (Leakage Önleme)
    print(f"\n{LINE}")
    print("  2) 25 Sınıflı Temiz Veri Listelerinin Yüklenmesi (Leakage Önleme)")
    print(LINE)
    train_25_hashes, eval_25_hashes = load_known_25class_hashes()

    # 3. Varsa Mevcut Staging Dosyasını Yükle ve Doğrula (Resumable Staging)
    print(f"\n{LINE}")
    print("  3) Staging Alanının İncelenmesi ve Doğrulanması (Varsa Devralma)")
    print(LINE)
    staged_records, staged_hashes, staged_counts = verify_and_load_staging_records(
        existing_hashes=existing_hashes,
        train_25_hashes=train_25_hashes,
        eval_25_hashes=eval_25_hashes,
    )

    # 4. Kategori Durumunun ve İhtiyaçların Hesaplanması
    current_total_per_category: dict[str, int] = {}
    needed_per_category: dict[str, int] = {}

    for cat in ALL_10_OOD_CATEGORIES:
        have_cnt = existing_counts.get(cat, 0) + staged_counts.get(cat, 0)
        current_total_per_category[cat] = have_cnt
        if cat in PENDING_OOD_CATEGORIES:
            needed_per_category[cat] = max(0, TARGET_PER_CLASS - have_cnt)

    total_new_needed = sum(needed_per_category.values())
    all_ten_ready = (
        len(existing_records) + len(staged_records) >= TOTAL_SAMPLES_TARGET
        and all(current_total_per_category.get(c, 0) >= TARGET_PER_CLASS for c in ALL_10_OOD_CATEGORIES)
    )

    # Durum A: Asıl CSV zaten 600 örneğe sahip
    if len(existing_records) >= TOTAL_SAMPLES_TARGET and all(existing_counts.get(c, 0) >= TARGET_PER_CLASS for c in ALL_10_OOD_CATEGORIES):
        print(f"\n  ✓ BİLGİ: '{EXISTING_OOD_CSV.name}' içinde 10 kategorinin tamamı ({len(existing_records):,} örnek) zaten mevcuttur.")
        print("     Hedeflenen 600 örneğe daha önce ulaşılmıştır; yeni indirme gerekmemektedir.")
        print("     Program güvenle sonlandırılıyor.\n")
        sys.exit(0)

    # Durum B: Mevcut CSV + Staging toplam 600 örneğe ulaştı (İndirme yapmadan birleştirilebilir!)
    if all_ten_ready and staged_records:
        print(f"\n  🎯 BİLGİ: Mevcut kayıtlar ({len(existing_records)}) + Staging kayıtları ({len(staged_records)})")
        print("     toplam 600 örneğe (10 kategori x 60) zaten ulaşmıştır! Yeni indirmeye gerek yoktur.")

        if args.dry_run:
            print("  🔍 --dry-run modu aktif: Bütünlük teyit edildi, birleştirme yapılmadan sonlandırılıyor.")
            sys.exit(0)

        # Güvenli yedek al ve atomik birleştir
        create_backup_of_existing_ood()
        commit_extended_ood_dataset_atomic(existing_records, staged_records)
        save_extension_report(
            existing_records=existing_records,
            staged_records=staged_records,
            excluded_log=[],
            all_targets_met=True,
            committed_to_main_csv=True,
            output_path=EXTEND_REPORT_JSON,
        )
        print_summary_report(
            existing_records=existing_records,
            staged_records=staged_records,
            excluded_log=[],
            all_targets_met=True,
            committed_to_main_csv=True,
        )
        print(f"  İşlem başarıyla tamamlandı: {time.time() - start_time:.1f} saniye.\n")
        sys.exit(0)

    # Durum C: Hala eksik görsel var
    print(f"\n  Toplanması Gereken Net Görsel Sayısı: {total_new_needed} adet")
    for cat, need_cnt in needed_per_category.items():
        have_cnt = current_total_per_category[cat]
        print(f"    • {cat:<20s}: {have_cnt}/60 mevcut (eksik: {need_cnt})")

    # Dry-run modunda çıkış: Hiçbir yedek veya disk dosyası oluşturulmaz
    if args.dry_run:
        print("\n  🔍 --dry-run modu aktif: Bütünlük denetimi başarılı.")
        print("     Hiçbir dosya değiştirilmedi, yedek yazılmadı ve ağ işlemi başlatılmadı.")
        sys.exit(0)

    # 5. Gerçek Çalıştırma İçin Güvenli Yedek Al (Yalnızca dry-run değilse çalışır)
    print(f"\n{LINE}")
    print("  4) Güvenli Yedekleme")
    print(LINE)
    create_backup_of_existing_ood()

    # 6. Ağ Tüketimi ve Akış Bilgilendirmesi
    print(f"\n{LINE}")
    print("  5) Ağ Tüketimi ve Parquet Akış Bilgilendirmesi")
    print(LINE)
    print("  📢 ÖNEMLİ TEKNİK BİLGİ:")
    print("     1. '--max-inspect' parametresi taranacak akış örneği adedidir; indirme bayt boyutu DEĞİLDİR.")
    print("     2. Hugging Face akışında Parquet parçaları HTTP üzerinden çekilir; 'decode=False' ile")
    print("        yalnızca hedef örneklerin pikselleri Pillow tarafından açılır, gereksiz bellek önlenir.")
    print("     3. Ağ tüketimi (~400 MB - 1.5 GB) tahminidir ve kesin bayt garantisi verilemez.")
    print("     4. Hedeflenen eksik sınıflar tamamlandığı anda akış derhal otomatik olarak DURDURULACAKTIR.")

    # 7. Food-101 Train Akışını Başlat (decode=False korumasıyla)
    print(f"\n{LINE}")
    print("  6) Food-101 'train' Akışının Bağlanması (decode=False)")
    print(LINE)
    try:
        stream_dataset = load_dataset(
            SOURCE_DATASET_NAME,
            split=SOURCE_SPLIT,
            streaming=True,
        ).cast_column("image", DatasetImage(decode=False))
        print(f"  ✓ {SOURCE_DATASET_NAME} / {SOURCE_SPLIT} akışı başarıyla bağlandı (decode=False aktif).")
    except Exception as exc:
        print(f"\n❌ Food-101 akışı bağlanamadı: {exc}")
        print("   İnternet bağlantınızı kontrol edin.")
        sys.exit(1)

    # Korunacak hash'ler: Mevcut OOD hash'leri + staging hash'leri
    protected_hashes = existing_hashes | staged_hashes

    # 8. Eksik Örnekleri Topla ve Diske Yaz (Crash-Resilient Staging & Exclusive Creation)
    new_stream_records = []
    collected_counts = {}
    excluded_log = []
    all_targets_met = False

    try:
        new_stream_records, collected_counts, excluded_log, all_targets_met = collect_pending_ood_samples(
            stream_dataset=stream_dataset,
            pending_categories=PENDING_OOD_CATEGORIES,
            needed_per_category=needed_per_category,
            protected_hashes=protected_hashes,
            train_25_hashes=train_25_hashes,
            eval_25_hashes=eval_25_hashes,
            prior_staged_records=staged_records,
            max_stream_inspect=args.max_inspect,
            start_offset=args.start_offset,
        )
    except (KeyboardInterrupt, Exception) as stream_exc:
        print(f"\n⚠ AKIŞ İŞLEMİ KESİNTİYE UĞRADI / HATA: {stream_exc}")
        print(f"  ✓ Güvenlik devrede: O ana kadar toplanmış tüm görseller '{STAGING_OOD_CSV.name}' içine muhafaza edildi.")
        print(f"  ✓ Asıl '{EXISTING_OOD_CSV.name}' dosyası bozulmaması için DEĞİŞTİRİLMEDİ (Korundu: {len(existing_records)} satır).")

        # Staging dosyasındaki güncel durumu doğrula ve oku
        current_staged, _, _ = verify_and_load_staging_records(
            existing_hashes=existing_hashes,
            train_25_hashes=train_25_hashes,
            eval_25_hashes=eval_25_hashes,
        )
        save_extension_report(
            existing_records=existing_records,
            staged_records=current_staged,
            excluded_log=[],
            all_targets_met=False,
            committed_to_main_csv=False,
            output_path=EXTEND_REPORT_JSON,
        )
        print_summary_report(
            existing_records=existing_records,
            staged_records=current_staged,
            excluded_log=[],
            all_targets_met=False,
            committed_to_main_csv=False,
        )
        print("  Ağ bağlantınızı kontrol edip scripti tekrar çalıştırdığınızda işlem kaldığı yerden devam edecektir.\n")
        sys.exit(1)

    # 9. Başarıyla Tamamlanan Akış Sonrası Durum Değerlendirmesi
    all_staged_records = staged_records + new_stream_records

    if not all_staged_records:
        print("\n  ⚠ Doğrulanmış yeni kayıt bulunamadı; mevcut dosyalar aynen korunuyor.")
        sys.exit(0)

    # 10. Hedef Tamamlanma Durumu ve Atomik Birleştirme Kararı
    final_have_per_cat = defaultdict(int)
    for r in (existing_records + all_staged_records):
        final_have_per_cat[r.label] += 1

    final_all_targets_met = (
        len(existing_records) + len(all_staged_records) >= TOTAL_SAMPLES_TARGET
        and all(final_have_per_cat.get(c, 0) >= TARGET_PER_CLASS for c in ALL_10_OOD_CATEGORIES)
    )

    committed_to_main_csv = False

    if not final_all_targets_met and not args.allow_partial_commit:
        print("\n  ⚠ DİKKAT: Hedeflenen 600 örneğe henüz tam ulaşılamadı (kısmi ilerleme).")
        print(f"     Asıl '{EXISTING_OOD_CSV.name}' dosyası bozulmaması için DEĞİŞTİRİLMEDİ (Korundu: {len(existing_records)} satır).")
        print(f"     Doğrulanan {len(all_staged_records)} yeni görsel '{STAGING_OOD_CSV.name}' içinde güvenle saklandı.")
        print("     Tekrar çalıştırıldığında bu noktadan devam edilecektir.")
    else:
        # Atomik birleştirme (os.replace ile geçici dosyadan asıl dosyaya)
        commit_extended_ood_dataset_atomic(existing_records, all_staged_records)
        committed_to_main_csv = True

    # 11. Genişletme Raporunu Kaydet
    print(f"\n{LINE}")
    print("  7) Raporlama ve Kayıt")
    print(LINE)
    save_extension_report(
        existing_records=existing_records,
        staged_records=all_staged_records,
        excluded_log=excluded_log,
        all_targets_met=final_all_targets_met,
        committed_to_main_csv=committed_to_main_csv,
        output_path=EXTEND_REPORT_JSON,
    )

    # 12. Konsol Özet Tablosu
    print_summary_report(
        existing_records=existing_records,
        staged_records=all_staged_records,
        excluded_log=excluded_log,
        all_targets_met=final_all_targets_met,
        committed_to_main_csv=committed_to_main_csv,
    )

    elapsed = time.time() - start_time
    print(f"  İşlem tamamlanma süresi: {elapsed:.1f} saniye.\n")


if __name__ == "__main__":
    main()
