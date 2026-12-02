#!/usr/bin/env python3
"""
NutriAI — Alt Aşama 4A.2: Food-5K + Wikimedia Karma Non-Food Veri Hazırlama Betiği
==================================================================================
Onaylanan araştırma veri seti planı doğrultusunda EPFL MMSPG Food-5K arşivinden:
  - `training` bölümündeki `ClassID=0` (non-food) görsellerinden deterministik (`seed=42`)
    120 `dev_cal` adayı (+ başlangıçta 20 diske çıkarılmayan yedek aday kimliği),
  - `validation` bölümündeki `ClassID=0` (non-food) görsellerinden deterministik (`seed=42`)
    120 `dev_val` adayı (+ başlangıçta 20 diske çıkarılmayan yedek aday kimliği)
seçer; `evaluation` bölümündeki üyelerin görsel baytlarını kesinlikle açmaz, okumaz,
diske çıkarmaz ve tekil hash'lemez (Aşama 5 için dokunulmamış rezerv olarak korur).

Güvenlik ve Metodoloji Kuralları:
  - FTP erişim bilgileri kaynak koda veya loglara YAZILMAZ; yalnızca ortam değişkenlerinden
    (`FOOD5K_FTP_HOST`, `FOOD5K_FTP_USER`, `FOOD5K_FTP_PASSWORD`) okunur.
  - FTP erişilemezse alternatif bir kaynağa otomatik geçiş yapılmaz.
  - `extractall` kesinlikle kullanılmaz; ZIP üyelerinde path traversal, mutlak yol,
    sembolik bağ, mükerrer üye, beklenmeyen dosya tipi ve aşırı sıkıştırma oranı denetlenir.
  - Orijinal JPEG baytları korunur ve gerçek backend `validate_and_process_image` fonksiyonuyla
    doğrulanır (bozuk görseller ve >25 MP piksel bombaları elenir).
  - Mevcut 10.252 train/eval/OOD kaydı ve 84 Wikimedia kaydıyla tam SHA-256 çakışma kontrolü,
    600 OOD PNG + 84 Wikimedia PNG + Food-5K cal/val arasında pHash/dHash yakın-kopya kontrolü yapılır.
  - Kullanıcı incelemesi tamamlanıp `--confirm-review-completed` onayı verilmeden nihai
    `food5k_non_food_dev_cal.csv`, `food5k_non_food_dev_val.csv` ve `wikimedia_non_food_dev_49.csv`
    indeksleri oluşturulmaz.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import ftplib
import hashlib
import io
import json
import os
from pathlib import Path
import posixpath
import random
import re
import sys
from typing import Any
import zipfile

from PIL import Image, ImageOps

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent
DATA_DIR = ML_DIR / "data"
OUTPUTS_DIR = ML_DIR / "outputs"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.utils.image_processing import validate_and_process_image
from prepare_non_food_dataset import (
    CLEAN_EVAL_25_CSV,
    CLEAN_TRAIN_25_CSV,
    DECISION_CSV_REQUIRED_COLUMNS,
    DEV_CAL_CSV,
    DEV_VAL_CSV,
    DHASH_SUSPICIOUS_THRESHOLD,
    DecisionConflictError,
    DecisionValidationError,
    MAX_TOTAL_DISK_BYTES,
    NON_FOOD_AUDIT_DIR,
    NON_FOOD_IMAGES_DIR,
    NON_FOOD_SOURCES_DIR,
    OOD_EVAL_25_CSV,
    PHASH_SUSPICIOUS_THRESHOLD,
    SEED,
    SHA256_HEX_RE,
    STAGING_CSV as WIKIMEDIA_STAGING_CSV,
    STAGING_CSV_COLUMNS,
    VALID_REVIEW_STATUSES,
    apply_decisions_to_staging_rows,
    atomic_write_bytes,
    compute_dhash_64,
    compute_phash_64,
    file_sha256,
    hamming_distance_hex64,
    legacy_compat_image_hash,
    load_existing_project_hashes_and_ood_phashes,
    parse_iso8601_utc,
)

# ── Sabitler ve Dosya Yolları ─────────────────────────────────────────────────

TARGET_CAL_COUNT = 120
TARGET_VAL_COUNT = 120
INITIAL_RESERVE_IDS_PER_SPLIT = 20

MAX_SINGLE_MEMBER_BYTES = 10 * 1024 * 1024         # Tekil ZIP üyesi tavanı: 10 MB
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 1_500_000_000     # Toplam açık arşiv tavanı: 1.5 GB
MAX_ZIP_FILE_DOWNLOAD_BYTES = 700 * 1024 * 1024    # İndirilecek ZIP dosyası tavanı: 700 MB
MAX_COMPRESSION_RATIO = 50.0                       # Aşırı sıkıştırma (zip bomb) oranı sınırı
MIN_IMAGE_SHORT_EDGE = 128                         # Food-5K orijinal JPEG minimum kısa kenar

DEFAULT_ZIP_CACHE_PATH = NON_FOOD_SOURCES_DIR / "Food-5K.zip"
FOOD5K_IMAGES_DIR = DATA_DIR / "food5k_non_food"
HYBRID_CAL_DIR = DATA_DIR / "hybrid_calibration"

FOOD5K_STAGING_CSV = HYBRID_CAL_DIR / "food5k_non_food_staging.csv"
FOOD5K_DEV_CAL_CSV = HYBRID_CAL_DIR / "food5k_non_food_dev_cal.csv"
FOOD5K_DEV_VAL_CSV = HYBRID_CAL_DIR / "food5k_non_food_dev_val.csv"
WIKIMEDIA_DEV_49_CSV = HYBRID_CAL_DIR / "wikimedia_non_food_dev_49.csv"
FOOD5K_REPORT_JSON = OUTPUTS_DIR / "food5k_non_food_report.json"

EPFL_OFFICIAL_PAGE_URL = "https://www.epfl.ch/labs/mmspg/downloads/food-image-datasets/"
KAGGLE_MIRROR_URL = "https://www.kaggle.com/datasets/trolukovich/food5k-image-dataset"
EPFL_RESEARCH_LICENSE = "EPFL MMSPG Academic Research Only (Non-Commercial)"
EPFL_CITATION = (
    "Singla, A., Yuan, L., & Ebrahimi, T. (2016). Food/Non-food Image Classification "
    "and Food Categorization using Pre-Trained GoogLeNet Model. ACM MADiMa '16, pp. 3-11."
)

EPFL_FLAT_MEMBER_RE = re.compile(
    r"^(Food-5K/)?(training|validation|evaluation)/([01])_(0|[1-9]\d*)\.jpg$"
)
KAGGLE_SUBDIR_MEMBER_RE = re.compile(
    r"^(Food-5K/)?(training|validation|evaluation)/(non_food|food)/(0|[1-9]\d*)\.jpg$"
)
HARMLESS_OS_METADATA_NAMES = {".ds_store", "thumbs.db"}
ALLOWED_DOC_FILENAMES_RE = re.compile(r"^(?:Food-5K/)?(?:readme|license)[a-z0-9._-]*\.(?:txt|md)$", re.I)

FOOD5K_STAGING_CSV_COLUMNS = STAGING_CSV_COLUMNS + [
    "archive_layout",
    "archive_member_path",
]

FINAL_FOOD5K_CSV_COLUMNS = [
    "record_id",
    "calibration_split",
    "split_type",
    "expected_status",
    "category",
    "subcategory",
    "binary_label",
    "class_id",
    "source_dataset",
    "download_source",
    "archive_layout",
    "archive_member_path",
    "source_split",
    "original_id",
    "image_path",
    "width",
    "height",
    "original_sha256",
    "compat_rgb_sha256",
    "phash_64",
    "dhash_64",
    "license",
    "reuse_restrictions",
    "review_status",
    "reviewed_at_utc",
]

WIKIMEDIA_STRESS_CSV_COLUMNS = [
    "record_id",
    "evaluation_role",
    "expected_status",
    "category",
    "subcategory",
    "source_dataset",
    "original_id",
    "source_url",
    "title",
    "license",
    "license_url",
    "author_name",
    "uploader_user",
    "attribution",
    "image_path",
    "width",
    "height",
    "rgb_sha256",
    "compat_rgb_sha256",
    "phash_64",
    "dhash_64",
    "review_status",
    "reviewed_at_utc",
]


class ZipSecurityError(ValueError):
    """ZIP arşivinde güvenlik veya yapı ihlali tespit edildiğinde fırlatılır."""


class FinalizationGateError(RuntimeError):
    """Manuel inceleme tamamlanmadan nihai indeks üretilmeye çalışıldığında fırlatılır."""


# ── Toplam Disk Bütçesi Hesabı (Wikimedia + Food-5K + Önbellek ZIP <= 1 GB) ───


def compute_combined_non_food_disk_bytes(extra_paths: list[Path] | None = None) -> int:
    total = 0
    tracked_dirs = [
        NON_FOOD_IMAGES_DIR,
        NON_FOOD_SOURCES_DIR,
        FOOD5K_IMAGES_DIR,
        NON_FOOD_AUDIT_DIR,
    ]
    seen_files: set[Path] = set()
    for folder in tracked_dirs:
        if folder.is_dir():
            for p in folder.rglob("*"):
                if p.is_file():
                    rp = p.resolve()
                    if rp not in seen_files:
                        seen_files.add(rp)
                        total += rp.stat().st_size

    single_files = [
        WIKIMEDIA_STAGING_CSV,
        HYBRID_CAL_DIR / "non_food_candidate_license_manifest.json",
        OUTPUTS_DIR / "non_food_collection_report.json",
        FOOD5K_STAGING_CSV,
        FOOD5K_DEV_CAL_CSV,
        FOOD5K_DEV_VAL_CSV,
        WIKIMEDIA_DEV_49_CSV,
        FOOD5K_REPORT_JSON,
    ]
    if extra_paths:
        for ep in extra_paths:
            if ep.is_dir():
                for p in ep.rglob("*"):
                    if p.is_file():
                        rp = p.resolve()
                        if rp not in seen_files:
                            seen_files.add(rp)
                            total += rp.stat().st_size
            elif ep.is_file():
                rp = ep.resolve()
                if rp not in seen_files:
                    seen_files.add(rp)
                    total += rp.stat().st_size

    for sf in single_files:
        if sf.is_file():
            rp = sf.resolve()
            if rp not in seen_files:
                seen_files.add(rp)
                total += rp.stat().st_size

    return total


def enforce_combined_disk_budget(
    additional_bytes: int = 0,
    *,
    budget_limit: int = MAX_TOTAL_DISK_BYTES,
    extra_paths: list[Path] | None = None,
) -> int:
    used = compute_combined_non_food_disk_bytes(extra_paths=extra_paths)
    if used + additional_bytes > budget_limit:
        raise RuntimeError(
            f"1 GB toplam non-food disk bütçesi aşıldı: mevcut={used:,} bayt, "
            f"ek={additional_bytes:,} bayt, sınır={budget_limit:,} bayt."
        )
    return used


# ── Resmî EPFL FTP İndirme (Kimlik Bilgileri Yalnızca Ortam Değişkeninden) ────


def download_food5k_zip_from_official_ftp(
    dest_zip: Path,
    *,
    budget_limit: int = MAX_TOTAL_DISK_BYTES,
) -> Path:
    """
    `Food-5K.zip` arşivini yalnızca ortam değişkenlerindeki resmî FTP bilgileriyle indirir.
    Kimlik bilgileri kaynak koda veya log çıktısına ASLA yazılmaz.
    FTP başarısız olursa başka bir kaynağa otomatik geçiş yapmaz.
    """
    if dest_zip.is_file():
        enforce_combined_disk_budget(0, budget_limit=budget_limit, extra_paths=[dest_zip])
        print(
            f"Yerel ZIP arşivi bulundu: {dest_zip} ({dest_zip.stat().st_size / 1048576:.2f} MB); "
            "FTP bağlantısı kurulmadı ve arşivin ikinci kopyası oluşturulmadı."
        )
        return dest_zip

    host = (os.environ.get("FOOD5K_FTP_HOST") or "").strip()
    user = (os.environ.get("FOOD5K_FTP_USER") or "").strip()
    password = os.environ.get("FOOD5K_FTP_PASSWORD") or ""
    port = int((os.environ.get("FOOD5K_FTP_PORT") or "21").strip())
    remote_hint = (os.environ.get("FOOD5K_FTP_REMOTE_PATH") or "FoodImage/Food-5K.zip").strip()

    if not host or not user or not password:
        raise RuntimeError(
            "Food-5K.zip yerel önbellekte bulunamadı ve FTP ortam değişkenleri "
            "(FOOD5K_FTP_HOST, FOOD5K_FTP_USER, FOOD5K_FTP_PASSWORD) tanımlı değil. "
            "Kimlik bilgileri güvenlik gereği kaynak kodda tutulmamaktadır."
        )

    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_zip.with_suffix(".zip.part")
    base_used = enforce_combined_disk_budget(0, budget_limit=budget_limit)

    try:
        with ftplib.FTP() as ftp:
            ftp.connect(host=host, port=port, timeout=25)
            ftp.login(user=user, passwd=password)
            ftp.set_pasv(True)

            # Aday uzak dosya yollarını dene (parola/kullanıcı adı loglanmaz)
            candidate_remote_paths = [remote_hint, "Food-5K.zip", "/FoodImage/Food-5K.zip"]
            chosen_remote: str | None = None
            for rp in candidate_remote_paths:
                try:
                    sz = ftp.size(rp)
                    if sz is not None and sz > 0:
                        chosen_remote = rp
                        if sz > MAX_ZIP_FILE_DOWNLOAD_BYTES:
                            raise RuntimeError(f"Uzak arşiv boyutu sınırı aşıyor: {sz:,} bayt.")
                        enforce_combined_disk_budget(sz, budget_limit=budget_limit)
                        break
                except ftplib.error_perm:
                    continue

            if chosen_remote is None:
                chosen_remote = remote_hint

            bytes_written = 0
            with open(part_path, "wb") as out_f:
                def _on_chunk(chunk: bytes) -> None:
                    nonlocal bytes_written
                    bytes_written += len(chunk)
                    if bytes_written > MAX_ZIP_FILE_DOWNLOAD_BYTES:
                        raise RuntimeError("FTP indirme boyutu 700 MB üst sınırını aştı.")
                    if base_used + bytes_written > budget_limit:
                        raise RuntimeError("1 GB toplam non-food disk bütçesi indirme sırasında aşıldı.")
                    out_f.write(chunk)

                ftp.retrbinary(f"RETR {chosen_remote}", _on_chunk, blocksize=65536)
                out_f.flush()
                os.fsync(out_f.fileno())

        os.replace(part_path, dest_zip)
        print(f"Resmî FTP üzerinden Food-5K.zip indirildi ({dest_zip.stat().st_size / 1048576:.2f} MB).")
        return dest_zip
    except Exception as exc:
        if part_path.is_file():
            try:
                part_path.unlink()
            except OSError:
                pass
        # Hata mesajında olası kimlik bilgilerini maskele
        safe_msg = str(exc)
        for secret in (password, user):
            if secret:
                safe_msg = safe_msg.replace(secret, "<redacted>")
        raise RuntimeError(
            f"Resmî FTP üzerinden Food-5K indirilemedi ({type(exc).__name__}: {safe_msg}). "
            "Politika gereği alternatif kaynaktan otomatik indirme yapılmamıştır."
        ) from None


# ── ZIP Güvenlik Denetimi ve `evaluation` Dokunulmazlık Koruması ──────────────


def _validate_zip_member_safety(info: zipfile.ZipInfo) -> str:
    """Tekil ZIP üyesini path traversal, mutlak yol, symlink ve aşırı sıkıştırmaya karşı doğrular."""
    raw_name = info.filename
    if not raw_name or "\x00" in raw_name:
        raise ZipSecurityError("empty_or_null_byte_zip_path")
    if "\\" in raw_name or ":" in raw_name:
        raise ZipSecurityError(f"backslash_or_drive_in_zip_path:{raw_name!r}")
    if raw_name.startswith("/"):
        raise ZipSecurityError(f"absolute_zip_path:{raw_name!r}")

    parts = [p for p in raw_name.split("/") if p != ""]
    if any(p == ".." for p in parts):
        raise ZipSecurityError(f"path_traversal_in_zip:{raw_name!r}")

    norm = posixpath.normpath(raw_name)
    if norm.startswith("..") or norm.startswith("/"):
        raise ZipSecurityError(f"normalized_escape_in_zip:{raw_name!r}")

    # Şifreli üye kontrolü
    if info.flag_bits & 0x1:
        raise ZipSecurityError(f"encrypted_zip_member:{raw_name!r}")

    # Unix sembolik bağ (symlink) kontrolü (0o120000)
    unix_mode = (info.external_attr >> 16) & 0o170000
    if unix_mode == 0o120000:
        raise ZipSecurityError(f"symlink_zip_member:{raw_name!r}")

    if not info.is_dir():
        if info.file_size < 0 or info.file_size > MAX_SINGLE_MEMBER_BYTES:
            raise ZipSecurityError(
                f"member_size_out_of_bounds:{raw_name}:{info.file_size}"
            )
        if info.file_size > 65536:
            if info.compress_size <= 0:
                raise ZipSecurityError(f"invalid_zero_compressed_size:{raw_name}")
            ratio = info.file_size / float(info.compress_size)
            if ratio > MAX_COMPRESSION_RATIO:
                raise ZipSecurityError(
                    f"suspicious_compression_ratio:{raw_name}:{ratio:.1f}"
                )

    return norm


def _parse_food5k_member_path(norm_path: str) -> dict[str, Any] | None:
    """
    Hem orijinal EPFL düz biçimini (`training/0_ID.jpg`, `Food-5K/training/0_ID.jpg`)
    hem de Kaggle alt klasör biçimini (`training/non_food/ID.jpg`, `Food-5K/training/non_food/ID.jpg`)
    güvenli ve kesin kurallarla ayrıştırır.
    """
    m_epfl = EPFL_FLAT_MEMBER_RE.match(norm_path)
    if m_epfl is not None:
        return {
            "archive_layout": "epfl_flat",
            "root_prefix": m_epfl.group(1) or "",
            "split_name": m_epfl.group(2),
            "class_id": m_epfl.group(3),
            "img_num": int(m_epfl.group(4)),
        }

    m_kaggle = KAGGLE_SUBDIR_MEMBER_RE.match(norm_path)
    if m_kaggle is not None:
        class_folder = m_kaggle.group(3)
        return {
            "archive_layout": "kaggle_subdir",
            "root_prefix": m_kaggle.group(1) or "",
            "split_name": m_kaggle.group(2),
            "class_id": "0" if class_folder == "non_food" else "1",
            "img_num": int(m_kaggle.group(4)),
        }

    return None


def inspect_and_validate_food5k_zip(
    zf: zipfile.ZipFile,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """
    ZIP merkezi dizinini (`infolist`) hiçbir görsel baytını açmadan doğrular.
    Orijinal EPFL (`epfl_flat`) veya Kaggle (`kaggle_subdir`) biçimlerinden yalnızca tek bir
    tutarlı yapıyı kabul eder; karışık, tutarsız veya geçersiz yapıları reddeder.
    `evaluation/` ve `food` (`ClassID=1`) üyelerinin YALNIZCA dizin başlık sayılarını kaydeder;
    içeriklerini kesinlikle açmaz ve aday listesine dahil etmez.
    """
    seen_norm_paths: set[str] = set()
    seen_logical_keys: set[tuple[str, str, int]] = set()
    detected_layout: str | None = None
    detected_root_prefix: str | None = None
    total_uncompressed = 0
    ignored_os_meta = 0

    # Yalnızca training ve validation ClassID=0 adayları saklanır
    non_food_members_by_split: dict[str, list[dict[str, Any]]] = {
        "training": [],
        "validation": [],
    }
    header_counts: dict[str, dict[str, int]] = {
        "training": {"0": 0, "1": 0},
        "validation": {"0": 0, "1": 0},
        "evaluation": {"0": 0, "1": 0},
    }

    for info in zf.infolist():
        norm_path = _validate_zip_member_safety(info)
        low_norm = norm_path.lower()

        if info.is_dir():
            continue

        if low_norm in seen_norm_paths:
            raise ZipSecurityError(f"duplicate_zip_member:{norm_path}")
        seen_norm_paths.add(low_norm)

        total_uncompressed += info.file_size
        if total_uncompressed > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
            raise ZipSecurityError(
                f"archive_total_uncompressed_exceeded:{total_uncompressed}"
            )

        base_low = posixpath.basename(low_norm)
        if (
            low_norm.startswith("__macosx/")
            or base_low.startswith("._")
            or base_low in HARMLESS_OS_METADATA_NAMES
        ):
            ignored_os_meta += 1
            continue

        if ALLOWED_DOC_FILENAMES_RE.match(norm_path):
            continue

        parsed = _parse_food5k_member_path(norm_path)
        if parsed is None:
            raise ZipSecurityError(f"unexpected_zip_member_type_or_path:{norm_path}")

        if detected_layout is None:
            detected_layout = parsed["archive_layout"]
            detected_root_prefix = parsed["root_prefix"]
        else:
            if parsed["archive_layout"] != detected_layout:
                raise ZipSecurityError(
                    f"mixed_archive_layouts:{detected_layout}_vs_{parsed['archive_layout']}:{norm_path}"
                )
            if parsed["root_prefix"] != detected_root_prefix:
                raise ZipSecurityError(
                    f"inconsistent_archive_root_prefix:{detected_root_prefix!r}_vs_{parsed['root_prefix']!r}:{norm_path}"
                )

        split_name = parsed["split_name"]
        class_id = parsed["class_id"]
        img_num = parsed["img_num"]

        logical_key = (split_name, class_id, img_num)
        if logical_key in seen_logical_keys:
            raise ZipSecurityError(f"duplicate_logical_member_id:{norm_path}")
        seen_logical_keys.add(logical_key)

        header_counts[split_name][class_id] += 1

        # BİLİMSEL KORUMA: evaluation bölümü ve ClassID=1 (food) yemek görselleri aday kuyruğuna GİRMEZ
        if split_name in ("training", "validation") and class_id == "0":
            non_food_members_by_split[split_name].append(
                {
                    "zip_filename": info.filename,
                    "norm_path": norm_path,
                    "archive_layout": detected_layout,
                    "source_split": split_name,
                    "class_id": 0,
                    "image_num": img_num,
                    "short_name": f"0_{img_num}.jpg",
                    "declared_size": info.file_size,
                }
            )

    if detected_layout is None:
        raise ZipSecurityError("empty_or_unrecognized_food5k_archive")

    for sp in ("training", "validation"):
        non_food_members_by_split[sp].sort(key=lambda x: (x["image_num"], x["norm_path"]))
        if not non_food_members_by_split[sp]:
            raise ZipSecurityError(f"missing_non_food_candidates_in_split:{sp}")

    zip_summary = {
        "archive_layout": detected_layout,
        "archive_root_prefix": detected_root_prefix or "",
        "header_counts_by_split_and_class": header_counts,
        "ignored_os_metadata_entries": ignored_os_meta,
        "total_uncompressed_bytes_declared": total_uncompressed,
        "evaluation_members_opened_or_hashed": 0,
        "food_class1_members_opened_or_hashed": 0,
        "evaluation_isolation_note": (
            "Food-5K evaluation bölümü üyelerinin yalnızca ZIP merkezi dizin (header) sayıları "
            "kontrol edilmiştir; hiçbir evaluation görseli açılmamış, çıkarılmamış ve "
            "tekil hash hesaplamasına dahil edilmemiştir. Bağımsızlık doğrulaması Aşama 5'te "
            "nihai metriklerden önce yapılacaktır."
        ),
    }
    return non_food_members_by_split, zip_summary


def read_zip_member_bounded(zf: zipfile.ZipFile, zip_filename: str, declared_size: int) -> bytes:
    """
    Seçilen tekil `training` veya `validation` non-food (`ClassID=0` / `non_food`) üyesini
    akış sınırıyla okur. `evaluation` veya `food` (`ClassID=1`) üyesi okumaya çalışılırsa
    `zf.open` çağrılmadan anında çalışma zamanı hatası fırlatır.
    """
    raw_clean = zip_filename.replace("\\", "/").lstrip("/")
    norm_check = f"/{raw_clean}"
    if "/evaluation/" in norm_check.lower():
        raise RuntimeError(
            f"KESİN YASAK İHLALİ: evaluation bölümü üyesi açılamaz: {zip_filename}"
        )

    parsed = _parse_food5k_member_path(posixpath.normpath(raw_clean))
    if parsed is None:
        raise ZipSecurityError(f"unexpected_zip_member_type_or_path:{zip_filename}")
    if parsed["split_name"] == "evaluation":
        raise RuntimeError(
            f"KESİN YASAK İHLALİ: evaluation bölümü üyesi açılamaz: {zip_filename}"
        )
    if parsed["class_id"] != "0":
        raise RuntimeError(
            f"KESİN YASAK İHLALİ: food (ClassID=1) yemek görseli açılamaz: {zip_filename}"
        )

    chunks: list[bytes] = []
    total_read = 0
    hard_cap = min(MAX_SINGLE_MEMBER_BYTES, max(declared_size, 0) + 1)
    with zf.open(zip_filename, mode="r") as member_fp:
        while True:
            buf = member_fp.read(65536)
            if not buf:
                break
            total_read += len(buf)
            if total_read > MAX_SINGLE_MEMBER_BYTES or total_read > hard_cap:
                raise ZipSecurityError(
                    f"zip_member_stream_exceeded_declared_or_max_size:{zip_filename}"
                )
            chunks.append(buf)
    return b"".join(chunks)


# ── Deterministik Permütasyon, Gerçek Backend Ön İşleme ve Aday Hazırlama ────


def build_deterministic_split_permutation(
    members: list[dict[str, Any]],
    *,
    source_split: str,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """
    Belirli bir bölümün (`training` veya `validation`) sıralı adaylarını `seed=42` ile
    deterministik olarak karıştırır; bölümler asla birbirine karıştırılmaz.
    Sıralama kanonik `image_num` üzerinden yapıldığı için hem EPFL hem Kaggle biçiminde
    birebir aynı deterministik permütasyon üretilir.
    """
    ordered = sorted(members, key=lambda x: int(x["image_num"]))
    rng = random.Random(f"{seed}:food5k_non_food:{source_split}")
    rng.shuffle(ordered)
    return ordered


def validate_food5k_jpeg_with_backend(raw_jpeg_bytes: bytes) -> dict[str, Any]:
    """
    Orijinal JPEG baytlarını hem gerçek backend `validate_and_process_image` fonksiyonundan
    geçirir (bozuk dosya ve >25 MP piksel bombası kontrolü) hem de hash/pHash/dHash üretir.
    """
    backend_res = validate_and_process_image(raw_jpeg_bytes, expected_format="JPEG", max_size=1024)
    if backend_res.error or not backend_res.processed_data:
        raise ValueError(f"backend_validation_rejected:{backend_res.error or 'empty'}")

    original_sha256 = hashlib.sha256(raw_jpeg_bytes).hexdigest()
    processed_sha256 = hashlib.sha256(backend_res.processed_data).hexdigest()

    with Image.open(io.BytesIO(raw_jpeg_bytes)) as raw_img:
        raw_img.load()
        if getattr(raw_img, "is_animated", False) or getattr(raw_img, "n_frames", 1) > 1:
            raise ValueError("animated_image_rejected")
        compat_rgb_sha256 = legacy_compat_image_hash(raw_img)
        oriented = ImageOps.exif_transpose(raw_img)
        w, h = oriented.size
        if min(w, h) < MIN_IMAGE_SHORT_EDGE:
            oriented.close()
            raise ValueError(f"resolution_too_low:{w}x{h}")
        rgb_oriented = oriented.convert("RGB")
        phash_64 = compute_phash_64(rgb_oriented)
        dhash_64 = compute_dhash_64(rgb_oriented)
        if oriented is not raw_img:
            oriented.close()
        rgb_oriented.close()

    return {
        "original_sha256": original_sha256,
        "compat_rgb_sha256": compat_rgb_sha256,
        "processed_jpeg_sha256": processed_sha256,
        "phash_64": phash_64,
        "dhash_64": dhash_64,
        "width": w,
        "height": h,
    }


def load_wikimedia_hashes_and_perceptual(
    wikimedia_staging_csv: Path = WIKIMEDIA_STAGING_CSV,
    data_dir: Path = DATA_DIR,
) -> tuple[set[str], list[dict[str, str]], list[dict[str, str]]]:
    """Mevcut 84 Wikimedia kaydının tüm SHA-256 ve pHash/dHash özetlerini salt okunur yükler."""
    if not wikimedia_staging_csv.is_file():
        return set(), [], []

    wm_hashes: set[str] = set()
    wm_perceptual: list[dict[str, str]] = []
    wm_approved_rows: list[dict[str, str]] = []

    with open(wikimedia_staging_csv, mode="r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for h_col in ("original_sha256", "rgb_sha256", "compat_rgb_sha256"):
                val = (row.get(h_col) or "").strip().lower()
                if val:
                    wm_hashes.add(val)
            wm_perceptual.append(
                {
                    "ref_id": f"wikimedia:{row['record_id']}",
                    "phash_64": row["phash_64"],
                    "dhash_64": row["dhash_64"],
                }
            )
            if row.get("review_status") == "approved":
                wm_approved_rows.append(dict(row))

    return wm_hashes, wm_perceptual, wm_approved_rows


def load_existing_food5k_staging(
    staging_csv: Path,
    images_root_parent: Path,
) -> list[dict[str, str]]:
    if not staging_csv.is_file():
        return []
    with open(staging_csv, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames not in (STAGING_CSV_COLUMNS, FOOD5K_STAGING_CSV_COLUMNS):
            raise ValueError(f"Food-5K staging sütun şeması uyumsuz: {reader.fieldnames}")
        rows = []
        for r in reader:
            d = dict(r)
            d.setdefault("archive_layout", "")
            d.setdefault("archive_member_path", "")
            rows.append(d)

    for r in rows:
        img_file = images_root_parent / r["image_path"]
        if not img_file.is_file():
            raise FileNotFoundError(f"Food-5K staging görseli eksik: {img_file}")
        if file_sha256(img_file) != r["rgb_sha256"]:
            raise ValueError(f"Food-5K staging görsel SHA-256 uyuşmazlığı: {r['record_id']}")
    return rows


def annotate_food5k_near_duplicates(
    rows: list[dict[str, str]],
    ood_perceptual: list[dict[str, str]],
    wm_perceptual: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """
    Aktif (rejected olmayan) Food-5K adaylarını:
      1) kendi içinde (özellikle training/dev_cal <-> validation/dev_val arasında),
      2) 600 fiziksel OOD PNG görseline karşı,
      3) 84 Wikimedia görseline karşı
    pHash <= 10 veya dHash <= 8 eşikleriyle denetler.
    """
    warnings_by_id: dict[str, list[str]] = defaultdict(list)
    pairs: list[dict[str, Any]] = []

    active_rows = [r for r in rows if r["review_status"] != "rejected"]

    for i in range(len(active_rows)):
        ri = active_rows[i]
        for j in range(i + 1, len(active_rows)):
            rj = active_rows[j]
            p_dist = hamming_distance_hex64(ri["phash_64"], rj["phash_64"])
            d_dist = hamming_distance_hex64(ri["dhash_64"], rj["dhash_64"])
            if p_dist <= PHASH_SUSPICIOUS_THRESHOLD or d_dist <= DHASH_SUSPICIOUS_THRESHOLD:
                cross_split = ri["source_split"] != rj["source_split"]
                pair_tag = "food5k_cal_vs_val" if cross_split else "food5k_within_split"
                warnings_by_id[ri["record_id"]].append(
                    f"{pair_tag}:{rj['record_id']}(pHash={p_dist},dHash={d_dist})"
                )
                warnings_by_id[rj["record_id"]].append(
                    f"{pair_tag}:{ri['record_id']}(pHash={p_dist},dHash={d_dist})"
                )
                pairs.append(
                    {
                        "pair_type": pair_tag,
                        "left_id": ri["record_id"],
                        "left_split": ri["source_split"],
                        "right_id": rj["record_id"],
                        "right_split": rj["source_split"],
                        "phash_distance": p_dist,
                        "dhash_distance": d_dist,
                    }
                )

    for ri in active_rows:
        for ref in ood_perceptual + wm_perceptual:
            p_dist = hamming_distance_hex64(ri["phash_64"], ref["phash_64"])
            d_dist = hamming_distance_hex64(ri["dhash_64"], ref["dhash_64"])
            if p_dist <= PHASH_SUSPICIOUS_THRESHOLD or d_dist <= DHASH_SUSPICIOUS_THRESHOLD:
                warnings_by_id[ri["record_id"]].append(
                    f"{ref['ref_id']}(pHash={p_dist},dHash={d_dist})"
                )
                pairs.append(
                    {
                        "pair_type": "food5k_vs_existing_pool",
                        "left_id": ri["record_id"],
                        "left_split": ri["source_split"],
                        "right_id": ref["ref_id"],
                        "phash_distance": p_dist,
                        "dhash_distance": d_dist,
                    }
                )

    for r in rows:
        r["near_dup_warning"] = "; ".join(warnings_by_id.get(r["record_id"], []))

    return pairs


def parse_and_validate_food5k_decisions_file(decisions_path: Path) -> list[dict[str, str]]:
    """
    Food-5K hızlı denetim karar dosyasını (CSV veya JSON) salt okunur doğrular.
    `category == 'food5k_non_food'` ve `subcategory == 'unlabeled_binary_non_food'`
    koşulunu, benzersiz `record_id`/`rgb_sha256` ve geçerli `review_status` alanlarını denetler.
    """
    if not decisions_path.is_file():
        raise FileNotFoundError(f"Food-5K karar dosyası bulunamadı: {decisions_path}")

    raw_text = decisions_path.read_text(encoding="utf-8")
    suffix = decisions_path.suffix.lower()
    raw_items: list[dict[str, Any]] = []

    if suffix == ".json":
        try:
            parsed_json = json.loads(raw_text)
        except Exception as exc:
            raise DecisionValidationError(f"invalid_json_format:{exc}") from exc
        if isinstance(parsed_json, dict):
            if "decisions" not in parsed_json or not isinstance(parsed_json["decisions"], list):
                raise DecisionValidationError("json_missing_decisions_list")
            raw_items = parsed_json["decisions"]
        elif isinstance(parsed_json, list):
            raw_items = parsed_json
        else:
            raise DecisionValidationError("json_root_must_be_object_or_list")
        for idx, item in enumerate(raw_items, start=1):
            if not isinstance(item, dict):
                raise DecisionValidationError(f"row_{idx}_not_an_object")
            missing_keys = [k for k in DECISION_CSV_REQUIRED_COLUMNS if k not in item]
            if missing_keys:
                raise DecisionValidationError(f"row_{idx}_missing_columns:{missing_keys}")
    elif suffix == ".csv":
        reader = csv.DictReader(io.StringIO(raw_text))
        if reader.fieldnames is None:
            raise DecisionValidationError("empty_csv_header")
        missing_cols = [c for c in DECISION_CSV_REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing_cols:
            raise DecisionValidationError(f"missing_csv_columns:{missing_cols}")
        for idx, row in enumerate(reader, start=1):
            if None in row or any(v is None for k, v in row.items() if k in DECISION_CSV_REQUIRED_COLUMNS):
                raise DecisionValidationError(f"row_{idx}_malformed_column_count")
            raw_items.append(row)
    else:
        raise DecisionValidationError(f"unsupported_decision_file_extension:{suffix}")

    if not raw_items:
        raise DecisionValidationError("empty_decisions_file")

    validated: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()

    for idx, item in enumerate(raw_items, start=1):
        rec_id = str(item.get("record_id") or "").strip()
        cat = str(item.get("category") or "").strip()
        sub = str(item.get("subcategory") or "").strip()
        status = str(item.get("review_status") or "").strip()
        reason = str(item.get("review_reason") or "").strip()
        note = str(item.get("reviewer_note") or "").strip()
        sha = str(item.get("rgb_sha256") or "").strip().lower()
        updated_at = str(item.get("updated_at") or "").strip()

        if not rec_id:
            raise DecisionValidationError(f"row_{idx}_missing_record_id")
        if rec_id in seen_ids:
            raise DecisionValidationError(f"duplicate_record_id:{rec_id}")
        seen_ids.add(rec_id)

        if not SHA256_HEX_RE.match(sha):
            raise DecisionValidationError(f"row_{idx}_invalid_sha256_format:{rec_id}")
        if sha in seen_shas:
            raise DecisionValidationError(f"duplicate_rgb_sha256:{sha}")
        seen_shas.add(sha)

        if cat != "food5k_non_food" or sub != "unlabeled_binary_non_food":
            raise DecisionValidationError(
                f"row_{idx}_invalid_food5k_category_or_sub:{rec_id}:{cat}/{sub}"
            )
        if status not in VALID_REVIEW_STATUSES:
            raise DecisionValidationError(f"row_{idx}_invalid_review_status:{rec_id}:{status!r}")

        parse_iso8601_utc(updated_at)
        validated.append(
            {
                "record_id": rec_id,
                "category": cat,
                "subcategory": sub,
                "review_status": status,
                "review_reason": reason,
                "reviewer_note": note,
                "rgb_sha256": sha,
                "updated_at": updated_at,
            }
        )

    return validated


def save_csv_atomic(rows: list[dict[str, Any]], columns: list[str], dest_csv: Path) -> None:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({c: r.get(c, "") for c in columns})
    atomic_write_bytes(dest_csv, buf.getvalue().encode("utf-8"))


# ── Aday Çıkarma / Yedek Tamamlama ve Nihai İndeks Üretimi ───────────────────


def stage_or_replenish_from_zip(
    *,
    zip_path: Path,
    staging_csv: Path = FOOD5K_STAGING_CSV,
    images_parent_dir: Path = DATA_DIR,
    report_json: Path = FOOD5K_REPORT_JSON,
    target_cal: int = TARGET_CAL_COUNT,
    target_val: int = TARGET_VAL_COUNT,
    initial_reserve_count: int = INITIAL_RESERVE_IDS_PER_SPLIT,
    decisions_csv: Path | None = None,
    allow_decision_override: bool = False,
    budget_limit: int = MAX_TOTAL_DISK_BYTES,
    seed: int = SEED,
    known_10252_override: set[str] | None = None,
    ood_perceptual_override: list[dict[str, str]] | None = None,
    wikimedia_staging_csv: Path = WIKIMEDIA_STAGING_CSV,
) -> dict[str, Any]:
    """
    `Food-5K.zip` arşivini doğrular, varsa kullanıcı kararlarını uygular ve her bölümde
    (`training` -> `dev_cal`, `validation` -> `dev_val`) aktif (`approved + pending_review`)
    sayısını hedefe tamamlayacak kadar adayı aynı deterministik `seed=42` permütasyonundan
    çıkarır. Başlangıçtaki 20 yedek aday kimliğini diske çıkarmadan rapora kaydeder.
    """
    tracked_extra = [
        zip_path,
        images_parent_dir / "food5k_non_food",
        staging_csv,
        report_json,
    ]
    enforce_combined_disk_budget(0, budget_limit=budget_limit, extra_paths=tracked_extra)

    if known_10252_override is not None and ood_perceptual_override is not None:
        known_10252 = set(known_10252_override)
        ood_perceptual = list(ood_perceptual_override)
    else:
        _, known_10252, ood_perceptual = load_existing_project_hashes_and_ood_phashes()

    wm_hashes, wm_perceptual, wm_approved_49 = load_wikimedia_hashes_and_perceptual(
        wikimedia_staging_csv=wikimedia_staging_csv
    )

    staged_rows = load_existing_food5k_staging(staging_csv, images_parent_dir)
    working_rows = [dict(r) for r in staged_rows]

    decision_summary: dict[str, Any] | None = None
    if decisions_csv is not None:
        parsed_decs = parse_and_validate_food5k_decisions_file(decisions_csv)
        working_rows, decision_summary = apply_decisions_to_staging_rows(
            working_rows, parsed_decs, allow_override=allow_decision_override
        )

    zip_whole_sha256 = file_sha256(zip_path)
    rejections: Counter[str] = Counter()
    newly_extracted = 0
    newly_created_files: list[Path] = []

    used_hashes = set(known_10252) | set(wm_hashes)
    seen_orig_ids: set[str] = set()
    existing_rec_ids: set[str] = set()
    for r in working_rows:
        existing_rec_ids.add(r["record_id"])
        seen_orig_ids.add(r["original_id"])
        used_hashes.update(
            {
                r["original_sha256"].lower(),
                r["rgb_sha256"].lower(),
                r["compat_rgb_sha256"].lower(),
            }
        )

    reserve_preview_by_split: dict[str, list[str]] = {}
    reserve_archive_members_by_split: dict[str, list[str]] = {}

    try:
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            members_by_split, zip_summary = inspect_and_validate_food5k_zip(zf)
            detected_layout = zip_summary["archive_layout"]
            is_kaggle_mirror = detected_layout == "kaggle_subdir"

            existing_layouts = {
                r.get("archive_layout", "") for r in working_rows if r.get("archive_layout")
            }
            if existing_layouts and existing_layouts != {detected_layout}:
                raise ZipSecurityError(
                    f"staging_vs_zip_layout_mismatch:{sorted(existing_layouts)}_vs_{detected_layout}"
                )

            split_targets = [
                ("training", "dev_cal", target_cal),
                ("validation", "dev_val", target_val),
            ]

            for source_split, target_role, target_count in split_targets:
                perm = build_deterministic_split_permutation(
                    members_by_split[source_split],
                    source_split=source_split,
                    seed=seed,
                )

                active_in_split = sum(
                    1
                    for r in working_rows
                    if r["source_split"] == source_split
                    and r["review_status"] in ("approved", "pending_review")
                )
                needed = max(0, target_count - active_in_split)

                cursor = 0
                while needed > 0 and cursor < len(perm):
                    cand = perm[cursor]
                    cursor += 1
                    orig_id = f"{source_split}/{cand['short_name']}"
                    if orig_id in seen_orig_ids:
                        continue

                    try:
                        raw_bytes = read_zip_member_bounded(
                            zf, cand["zip_filename"], cand["declared_size"]
                        )
                    except ZipSecurityError as z_err:
                        rejections[f"zip_stream:{str(z_err).split(':', 1)[0]}"] += 1
                        seen_orig_ids.add(orig_id)
                        continue

                    try:
                        validated = validate_food5k_jpeg_with_backend(raw_bytes)
                    except ValueError as v_err:
                        err_key = str(v_err).split(":", 1)[0][:40]
                        rejections[err_key] += 1
                        seen_orig_ids.add(orig_id)
                        continue

                    cand_hashes = {
                        validated["original_sha256"].lower(),
                        validated["compat_rgb_sha256"].lower(),
                    }
                    if cand_hashes & used_hashes:
                        rejections["exact_sha256_collision"] += 1
                        seen_orig_ids.add(orig_id)
                        continue

                    # Sıralı benzersiz record_id üretimi
                    seq = 1
                    prefix = "f5k_cal" if source_split == "training" else "f5k_val"
                    while f"{prefix}_{seq:04d}" in existing_rec_ids:
                        seq += 1
                    rec_id = f"{prefix}_{seq:04d}"

                    # Galeri uyumluluğu için dahili kanonik training/0_ID.jpg ve validation/0_ID.jpg yolu korunur
                    rel_img_path = f"food5k_non_food/{source_split}/{cand['short_name']}"
                    abs_img_path = images_parent_dir / rel_img_path
                    abs_img_path.parent.mkdir(parents=True, exist_ok=True)

                    enforce_combined_disk_budget(
                        len(raw_bytes) + 4096,
                        budget_limit=budget_limit,
                        extra_paths=tracked_extra,
                    )
                    if abs_img_path.is_file():
                        if file_sha256(abs_img_path) != validated["original_sha256"]:
                            raise RuntimeError(f"Mevcut JPEG dosyasıyla SHA-256 çelişkisi: {abs_img_path}")
                    else:
                        with open(abs_img_path, mode="xb") as out_jpg:
                            out_jpg.write(raw_bytes)
                        newly_created_files.append(abs_img_path)
                        if file_sha256(abs_img_path) != validated["original_sha256"]:
                            raise RuntimeError(f"JPEG geri-okuma SHA-256 hatası: {abs_img_path}")

                    # Yeni ve yedek adayların tamamı pending_review ve boş calibration_split ile başlar;
                    # Kaggle CC0 etiketi orijinal EPFL akademik araştırma lisansını geçersiz kılmaz.
                    row = {
                        "record_id": rec_id,
                        "category": "food5k_non_food",
                        "subcategory": "unlabeled_binary_non_food",
                        "expected_status": "not_food",
                        "calibration_split": "",
                        "source_dataset": "epfl_food_5k",
                        "source_split": source_split,
                        "original_id": orig_id,
                        "source_url": EPFL_OFFICIAL_PAGE_URL,
                        "download_url": KAGGLE_MIRROR_URL if is_kaggle_mirror else "",
                        "title": (
                            f"Food-5K {orig_id} [member:{cand['norm_path']}] "
                            f"(ClassID=0 non-food -> target:{target_role})"
                        ),
                        "license": EPFL_RESEARCH_LICENSE,
                        "license_url": EPFL_OFFICIAL_PAGE_URL,
                        "author_name": "Aggregated Research Benchmark (Singla et al., 2016)",
                        "uploader_user": (
                            "kaggle:trolukovich (origin:epfl_mmspg)"
                            if is_kaggle_mirror
                            else "epfl_mmspg"
                        ),
                        "attribution": EPFL_CITATION,
                        "author_key": f"epfl_food5k:{orig_id}",
                        "source_mime": "image/jpeg",
                        "reuse_restrictions": "research_only_no_commercial_distribution_no_app_bundling",
                        "width": str(validated["width"]),
                        "height": str(validated["height"]),
                        "image_path": rel_img_path,
                        "original_sha256": validated["original_sha256"],
                        "rgb_sha256": validated["original_sha256"],
                        "compat_rgb_sha256": validated["compat_rgb_sha256"],
                        "phash_64": validated["phash_64"],
                        "dhash_64": validated["dhash_64"],
                        "source_verification_status": (
                            "kaggle_mirror_of_epfl_food5k_unverified_official_byte_match_research_only"
                            if is_kaggle_mirror
                            else "epfl_layout_zip_unverified_official_byte_match_research_only"
                        ),
                        "food_absence_label_state": "food5k_binary_class0_pending_human_quick_audit",
                        "applied_transforms": (
                            f"preserved_original_jpeg;layout={detected_layout};"
                            f"member={cand['norm_path']};"
                            f"backend_validated_sha12={validated['processed_jpeg_sha256'][:12]}"
                        ),
                        "scene_group_key": f"food5k:{target_role}",
                        "near_dup_warning": "",
                        "review_status": "pending_review",
                        "review_reason": "",
                        "reviewer_note": "",
                        "reviewed_at_utc": "",
                        "archive_layout": detected_layout,
                        "archive_member_path": cand["norm_path"],
                    }

                    working_rows.append(row)
                    existing_rec_ids.add(rec_id)
                    seen_orig_ids.add(orig_id)
                    used_hashes.update(cand_hashes)
                    needed -= 1
                    newly_extracted += 1

                if needed > 0:
                    raise RuntimeError(
                        f"Food-5K {source_split} bölümünde yeterli geçerli aday bulunamadı (eksik={needed})."
                    )

                # Diske ÇIKARILMAYAN sıradaki 20 deterministik yedek aday kimliğini ve üye yolunu kaydet
                untouched_objs = [
                    m for m in perm if f"{source_split}/{m['short_name']}" not in seen_orig_ids
                ][:initial_reserve_count]
                reserve_preview_by_split[source_split] = [
                    f"{source_split}/{m['short_name']}" for m in untouched_objs
                ]
                reserve_archive_members_by_split[source_split] = [
                    m["norm_path"] for m in untouched_objs
                ]

        working_rows.sort(key=lambda r: (0 if r["source_split"] == "training" else 1, r["record_id"]))
        suspicious_pairs = annotate_food5k_near_duplicates(
            working_rows, ood_perceptual, wm_perceptual
        )
        enforce_combined_disk_budget(8192, budget_limit=budget_limit, extra_paths=tracked_extra)
        save_csv_atomic(working_rows, FOOD5K_STAGING_CSV_COLUMNS, staging_csv)
    except Exception:
        for created_fp in reversed(newly_created_files):
            try:
                created_fp.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    staged_rows = working_rows
    zip_size_bytes = zip_path.stat().st_size
    workspace_without_zip = compute_combined_non_food_disk_bytes(
        extra_paths=[images_parent_dir / "food5k_non_food", staging_csv, report_json]
    )
    disk_used = enforce_combined_disk_budget(0, budget_limit=budget_limit, extra_paths=tracked_extra)

    report_payload = {
        "stage": "4A.2_food5k_hybrid_staging",
        "seed": seed,
        "zip_path": str(zip_path),
        "zip_local_immutability_sha256": zip_whole_sha256,
        "zip_sha256_note": (
            "Bu özet yerel ZIP arşivinin sonraki aşamalarda değişmediğini doğrulamak içindir; "
            "EPFL tarafından yayımlanmış resmî bir özet değildir ve resmî arşivle birebir "
            "bayt eşleşmesi kanıtı olarak yorumlanamaz."
        ),
        "source_and_license_provenance": {
            "original_academic_dataset": "EPFL MMSPG Food-5K (Singla, Yuan & Ebrahimi, 2016)",
            "official_academic_url": EPFL_OFFICIAL_PAGE_URL,
            "actual_download_source": (
                f"Kaggle (trolukovich/food5k-image-dataset — {KAGGLE_MIRROR_URL})"
                if is_kaggle_mirror
                else "Local / EPFL flat archive layout"
            ),
            "detected_archive_layout": detected_layout,
            "kaggle_cc0_override_accepted": False,
            "official_epfl_archive_byte_equivalence_verified": False,
            "second_zip_copy_created": False,
        },
        "license_policy": {
            "food5k_research_exception_approved": True,
            "license": EPFL_RESEARCH_LICENSE,
            "citation": EPFL_CITATION,
            "restrictions": [
                "Orijinal akademik veri seti kaynağı EPFL MMSPG ve Singla vd. (2016) olarak korunmuştur.",
                "Kaggle üzerindeki CC0 etiketi orijinal EPFL araştırma lisansını geçersiz kılıyor kabul edilmemiştir.",
                "Resmî EPFL arşiviyle birebir içerik/bayt eşleşmesi doğrulanmış gibi gösterilmemektedir.",
                "Yalnızca yerel akademik araştırma, kalibrasyon ve değerlendirme içindir; GitHub'a, mobil uygulama paketine veya ticari dağıtıma dahil edilemez.",
                "Tekil görsel Creative Commons lisansı mevcut değildir ve uydurulmamıştır.",
            ],
        },
        "zip_inspection": zip_summary,
        "staging_counts": {
            "total_staged": len(staged_rows),
            "newly_extracted_this_run": newly_extracted,
            "by_source_split_and_status": {
                sp: dict(
                    sorted(
                        Counter(
                            r["review_status"] for r in staged_rows if r["source_split"] == sp
                        ).items()
                    )
                )
                for sp in ("training", "validation")
            },
            "wikimedia_approved_stress_pool_count": len(wm_approved_49),
        },
        "untouched_reserve_queue_preview_20_per_split": reserve_preview_by_split,
        "untouched_reserve_archive_members_20_per_split": reserve_archive_members_by_split,
        "decision_import_summary": decision_summary,
        "rejection_summary_this_run": dict(sorted(rejections.items())),
        "hash_and_near_duplicate_scope": {
            "exact_sha256_checked_against_10252_train_eval_ood": True,
            "exact_sha256_checked_against_84_wikimedia": True,
            "exact_and_perceptual_checked_between_food5k_cal_and_val": True,
            "perceptual_checked_against_600_ood_and_84_wikimedia": True,
            "physically_uncompared_datasets": [
                "TurkishFoods-25 train Arrow (8.507 — yalnızca kayıtlı SHA-256 karşılaştırıldı, pHash yapılmadı)",
                "TurkishFoods-25 eval Arrow (1.145 — yalnızca kayıtlı SHA-256 karşılaştırıldı, pHash yapılmadı)",
                "TurkishFoods-25 bağımsız test Arrow (1.147 — Aşama 5 öncesi kesinlikle dokunulmadı)",
                "Food-5K evaluation bölümü (500 non-food + 500 food — içerikleri açılmadı; bağımsızlık doğrulaması Aşama 5'te yapılacaktır)",
            ],
            "suspicious_near_duplicate_pair_count": len(suspicious_pairs),
            "suspicious_near_duplicate_pairs": suspicious_pairs,
        },
        "disk_usage": {
            "zip_archive_bytes": zip_size_bytes,
            "zip_archive_included_in_budget": True,
            "workspace_non_food_bytes_excluding_external_zip": workspace_without_zip,
            "combined_non_food_bytes": disk_used,
            "combined_non_food_mb": round(disk_used / (1024 * 1024), 2),
            "budget_limit_bytes": budget_limit,
            "within_1gb_budget": disk_used <= budget_limit,
        },
    }
    atomic_write_bytes(
        report_json,
        (json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    return report_payload


def finalize_verified_non_food_indexes(
    *,
    confirm_review_completed: bool,
    staging_csv: Path = FOOD5K_STAGING_CSV,
    images_parent_dir: Path = DATA_DIR,
    wikimedia_staging_csv: Path = WIKIMEDIA_STAGING_CSV,
    out_cal_csv: Path = FOOD5K_DEV_CAL_CSV,
    out_val_csv: Path = FOOD5K_DEV_VAL_CSV,
    out_wikimedia_csv: Path = WIKIMEDIA_DEV_49_CSV,
    target_cal: int = TARGET_CAL_COUNT,
    target_val: int = TARGET_VAL_COUNT,
) -> dict[str, Any]:
    """
    Yalnızca kullanıcı incelemesi tamamlanıp `--confirm-review-completed` açıkça verildiğinde
    ve bekleyen (`pending_review`) aday kalmadığında nihai modüler indeksleri oluşturur.
    """
    if not confirm_review_completed:
        raise FinalizationGateError(
            "Kullanıcı toplu inceleme onayı (--confirm-review-completed) verilmeden "
            "nihai Food-5K indeksleri oluşturulamaz!"
        )

    staged_rows = load_existing_food5k_staging(staging_csv, images_parent_dir)
    pending_rows = [r for r in staged_rows if r["review_status"] == "pending_review"]
    if pending_rows:
        raise FinalizationGateError(
            f"İncelemesi tamamlanmamış {len(pending_rows)} adet 'pending_review' kayıt var; "
            "tüm yedek ve aday görseller incelenmeden finalize yapılamaz!"
        )

    cal_approved = [
        r for r in staged_rows
        if r["source_split"] == "training" and r["review_status"] == "approved"
    ]
    val_approved = [
        r for r in staged_rows
        if r["source_split"] == "validation" and r["review_status"] == "approved"
    ]

    if len(cal_approved) != target_cal or len(val_approved) != target_val:
        raise FinalizationGateError(
            f"Onaylı kayıt sayıları hedefle eşleşmiyor: "
            f"training/dev_cal={len(cal_approved)} (beklenen {target_cal}), "
            f"validation/dev_val={len(val_approved)} (beklenen {target_val}). "
            "Eksik adayları yedek kuyruğundan tamamlamak için önce sync-review çalıştırın."
        )

    cal_shas = {r["original_sha256"] for r in cal_approved} | {r["compat_rgb_sha256"] for r in cal_approved}
    val_shas = {r["original_sha256"] for r in val_approved} | {r["compat_rgb_sha256"] for r in val_approved}
    if cal_shas & val_shas:
        raise FinalizationGateError("Food-5K dev_cal ve dev_val arasında SHA-256 çakışması tespit edildi!")

    def _to_final_food5k_rows(src_list: list[dict[str, str]], split_tag: str) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for r in src_list:
            arc_layout = r.get("archive_layout", "")
            dl_src = (
                "kaggle_trolukovich_food5k_mirror"
                if arc_layout == "kaggle_subdir"
                else "epfl_layout_local_or_ftp"
            )
            out.append(
                {
                    "record_id": r["record_id"],
                    "calibration_split": split_tag,
                    "split_type": "NON_FOOD",
                    "expected_status": "not_food",
                    "category": "food5k_non_food",
                    "subcategory": "unlabeled_binary_non_food",
                    "binary_label": "non_food",
                    "class_id": "0",
                    "source_dataset": "epfl_food_5k",
                    "download_source": dl_src,
                    "archive_layout": arc_layout,
                    "archive_member_path": r.get("archive_member_path", ""),
                    "source_split": r["source_split"],
                    "original_id": r["original_id"],
                    "image_path": r["image_path"],
                    "width": r["width"],
                    "height": r["height"],
                    "original_sha256": r["original_sha256"],
                    "compat_rgb_sha256": r["compat_rgb_sha256"],
                    "phash_64": r["phash_64"],
                    "dhash_64": r["dhash_64"],
                    "license": r["license"],
                    "reuse_restrictions": r["reuse_restrictions"],
                    "review_status": "approved",
                    "reviewed_at_utc": r["reviewed_at_utc"],
                }
            )
        return out

    final_cal_rows = _to_final_food5k_rows(cal_approved, "dev_cal")
    final_val_rows = _to_final_food5k_rows(val_approved, "dev_val")

    _, _, wm_approved = load_wikimedia_hashes_and_perceptual(
        wikimedia_staging_csv=wikimedia_staging_csv
    )
    wm_stress_rows: list[dict[str, str]] = []
    for r in wm_approved:
        wm_stress_rows.append(
            {
                "record_id": r["record_id"],
                "evaluation_role": "supplementary_stress_test_only_do_not_calibrate",
                "expected_status": "not_food",
                "category": r["category"],
                "subcategory": r["subcategory"],
                "source_dataset": r["source_dataset"],
                "original_id": r["original_id"],
                "source_url": r["source_url"],
                "title": r["title"],
                "license": r["license"],
                "license_url": r["license_url"],
                "author_name": r.get("author_name", ""),
                "uploader_user": r.get("uploader_user", ""),
                "attribution": r["attribution"],
                "image_path": r["image_path"],
                "width": r["width"],
                "height": r["height"],
                "rgb_sha256": r["rgb_sha256"],
                "compat_rgb_sha256": r["compat_rgb_sha256"],
                "phash_64": r["phash_64"],
                "dhash_64": r["dhash_64"],
                "review_status": "approved",
                "reviewed_at_utc": r.get("reviewed_at_utc", ""),
            }
        )

    save_csv_atomic(final_cal_rows, FINAL_FOOD5K_CSV_COLUMNS, out_cal_csv)
    save_csv_atomic(final_val_rows, FINAL_FOOD5K_CSV_COLUMNS, out_val_csv)
    if wm_stress_rows:
        save_csv_atomic(wm_stress_rows, WIKIMEDIA_STRESS_CSV_COLUMNS, out_wikimedia_csv)

    return {
        "dev_cal_count": len(final_cal_rows),
        "dev_val_count": len(final_val_rows),
        "wikimedia_stress_count": len(wm_stress_rows),
    }


# ── CLI Giriş Noktası ─────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NutriAI Alt Aşama 4A.2 — Food-5K + Wikimedia Karma Non-Food Hazırlama Betiği"
    )
    parser.add_argument(
        "--mode",
        choices=("prepare", "sync-review", "finalize", "verify-only"),
        default="prepare",
        help=(
            "'prepare': FTP/yerel ZIP'ten 120+120 pending_review aday hazırlar; "
            "'sync-review': inceleme kararlarını uygular ve reddedilenleri yedekten tamamlar; "
            "'finalize': inceleme onayı sonrası nihai CSV indekslerini üretir; "
            "'verify-only': çevrimdışı bütünlük kontrolü yapar."
        ),
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=DEFAULT_ZIP_CACHE_PATH,
        help="Yerel Food-5K.zip önbellek yolu (yoksa prepare kipinde resmî FTP ortam değişkenleriyle indirilir).",
    )
    parser.add_argument(
        "--decisions-csv",
        type=Path,
        default=None,
        help="Kullanıcının dışa aktardığı hızlı denetim karar dosyası (CSV veya JSON).",
    )
    parser.add_argument(
        "--allow-decision-override",
        action="store_true",
        help="Mevcut kararların üzerine yazılmasına açık kullanıcı onayı verir.",
    )
    parser.add_argument(
        "--confirm-review-completed",
        action="store_true",
        help="finalize kipinde tüm görsellerin manuel/toplu incelendiğini açıkça onaylar.",
    )
    parser.add_argument("--target-cal", type=int, default=TARGET_CAL_COUNT)
    parser.add_argument("--target-val", type=int, default=TARGET_VAL_COUNT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    protected_before = {
        "dev_cal_csv": file_sha256(DEV_CAL_CSV),
        "dev_val_csv": file_sha256(DEV_VAL_CSV),
        "clean_eval_25_csv": file_sha256(CLEAN_EVAL_25_CSV),
        "ood_eval_25_csv": file_sha256(OOD_EVAL_25_CSV),
        "wikimedia_staging_csv": file_sha256(WIKIMEDIA_STAGING_CSV),
    }

    if args.mode == "prepare":
        zip_file = download_food5k_zip_from_official_ftp(args.zip_path)
        rep = stage_or_replenish_from_zip(
            zip_path=zip_file,
            target_cal=args.target_cal,
            target_val=args.target_val,
        )
        print(
            f"Food-5K aday hazırlama tamamlandı: toplam={rep['staging_counts']['total_staged']}, "
            f"yeni={rep['staging_counts']['newly_extracted_this_run']}, "
            f"disk={rep['disk_usage']['combined_non_food_mb']} MB"
        )
    elif args.mode == "sync-review":
        if args.decisions_csv is None:
            raise ValueError("--mode sync-review için --decisions-csv zorunludur.")
        if not args.zip_path.is_file():
            raise FileNotFoundError(f"Yedek tamamlama için yerel ZIP bulunamadı: {args.zip_path}")
        rep = stage_or_replenish_from_zip(
            zip_path=args.zip_path,
            target_cal=args.target_cal,
            target_val=args.target_val,
            decisions_csv=args.decisions_csv,
            allow_decision_override=args.allow_decision_override,
        )
        print(
            f"İnceleme senkronizasyonu ve yedek tamamlama tamamlandı: "
            f"yeni_yedek={rep['staging_counts']['newly_extracted_this_run']}, "
            f"durum={rep['staging_counts']['by_source_split_and_status']}"
        )
    elif args.mode == "finalize":
        res = finalize_verified_non_food_indexes(
            confirm_review_completed=args.confirm_review_completed,
            target_cal=args.target_cal,
            target_val=args.target_val,
        )
        print(f"Nihai indeksler oluşturuldu: {res}")
    elif args.mode == "verify-only":
        rows = load_existing_food5k_staging(FOOD5K_STAGING_CSV, DATA_DIR)
        print(f"Çevrimdışı doğrulama başarılı: {len(rows)} Food-5K staging kaydı doğrulandı.")

    protected_after = {
        "dev_cal_csv": file_sha256(DEV_CAL_CSV),
        "dev_val_csv": file_sha256(DEV_VAL_CSV),
        "clean_eval_25_csv": file_sha256(CLEAN_EVAL_25_CSV),
        "ood_eval_25_csv": file_sha256(OOD_EVAL_25_CSV),
        "wikimedia_staging_csv": file_sha256(WIKIMEDIA_STAGING_CSV),
    }
    if protected_before != protected_after:
        raise AssertionError("Korunan CSV dosyalarından birinin SHA-256 değeri değişti!")

    return 0


if __name__ == "__main__":
    sys.exit(main())
