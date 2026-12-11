#!/usr/bin/env python3
"""
NutriAI — Alt Aşama 4A.3: LezizNet Türk Mutfağı OOD Veri Seti Hazırlama Betiği
===============================================================================
Onaylanan Seçenek A doğrultusunda (`lokma` çıkarılıp `sucuk` eklenerek) 12 Türk mutfağı
OOD sınıfı (`kadayıf, pide, dondurma, kaymak, menemen, künefe, sütlaç, kumpir, cacık,
kokoreç, poğaça, sucuk`) için `$HOME/Downloads/1782763696129-LezizNet.tar.gz` arşivini
kopyalamadan ve tamamını diske çıkarmadan akış modunda (`r|gz`) işler:

  - `dev_cal`       : 12 sınıf × 5 onaylı görsel = 60 görsel
  - `dev_val`       : 12 sınıf × 5 onaylı görsel = 60 görsel
  - `test_reserve`  : 12 sınıf × 5 kilitli görsel = 60 görsel (+ kilitli test yedekleri)
  - Toplam hedef    : 180 görsel (`seed=42`)

Temel Güvenlik ve Metodoloji Kuralları:
  1. Arşiv SHA-256 doğrulaması yapılır; `extractall` ASLA kullanılmaz; path traversal,
     mutlak yol, sürücü harfi, symlink, hardlink ve özel aygıt üyeleri engellenir.
  2. Python 3.13 uyumluluğu için `metadata.tsv` okumada `extractfile(...).read()` ve
     `io.StringIO` kullanılır (`TextIOWrapper` kullanılmaz).
  3. Yalnızca `label_confidence == 'high'` ve tek etiketli adaylar seçilir; `kumpir`
     sınıfındaki tereyağı heykeli olarak tespit edilen 2 kayıt ve `sucuk` sınıfında açıkça
     `cevizli sucuk`, `köme` veya `pestil` olarak etiketlenen tatlı varyantları gerekçeli
     biçimde hariç tutulur. Belirsiz örnekler insan incelemesine bırakılır.
  4. Yön bağımsız minimum çözünürlük (`kısa kenar >= 256` ve `uzun kenar >= 320`, dolayısıyla
     `kısa kenar >= 224`), gerçek backend `validate_and_process_image` uyumluluğu, tam SHA-256
     ve `pHash`/`dHash` yakın-tekrar kontrolleri (mevcut erişilebilir proje veri kümeleri dahil)
     uygulanır. Korunan eski bağımsız test kümeleri kesinlikle açılmaz.
  5. Çekim serisi bazlı grup ayrımı (`creator_series`; `creator_strict` kullanılmaz) yalnızca
     sınıf içinde değil, 12 sınıfın tamamında küresel olarak uygulanır: aynı çekim serisi
     farklı yemek sınıflarında yer alsa bile farklı veri bölümlerine (`dev_cal`, `dev_val`,
     `test_reserve`) atanmaz. Hedef sağlanamazsa kural ASLA sessizce gevşetilmez,
     `GroupSplitInfeasibleError` ile açıkça raporlanıp durulur.
  6. Bağımsız test (`test_reserve`) adayları ve yedekleri geliştirme kümelerinden önceden
     ayrılır; görselleri Aşama 4 kalibrasyon galerisine veya kolajlara kesinlikle dahil edilmez
     ve Aşama 4'te `approved` olarak işaretlenmez (`locked_unreviewed_phase5`).
  7. `food_score` kesin eleme eşiği olarak kullanılmaz; yalnızca sıralama ve inceleme önceliği
     sinyali olarak değerlendirilir. Hiçbir görsel otomatik onaylanmaz.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import posixpath
import re
import shutil
import sys
import tarfile
from typing import Any

from PIL import Image, ImageOps

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent
DATA_DIR = ML_DIR / "data"
OUTPUTS_DIR = ML_DIR / "outputs"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.services.hybrid_food_analyzer import RAW_CLASS_ALIASES, normalize_food_label
from app.utils.image_processing import (
    ALLOWED_PILLOW_FORMATS,
    MAX_ALLOWED_PIXELS,
    MAX_FILE_SIZE_BYTES,
    validate_and_process_image,
)
from build_leziznet_review_pack import (
    DEFAULT_AUDIT_DIR,
    DEFAULT_COLLAGES_DIR,
    DEFAULT_DEV_STAGING_CSV,
    DEFAULT_REVIEW_HTML,
    generate_review_pack_from_staging,
    order_classes_by_priority,
    slugify_class_name,
)
from prepare_food5k_non_food import (
    FOOD5K_DEV_CAL_CSV,
    FOOD5K_DEV_VAL_CSV,
    FOOD5K_IMAGES_DIR,
    FOOD5K_STAGING_CSV,
    WIKIMEDIA_DEV_49_CSV,
    save_csv_atomic,
)
from prepare_non_food_dataset import (
    CLEAN_EVAL_25_CSV,
    CLEAN_TRAIN_25_CSV,
    DEV_CAL_CSV,
    DEV_VAL_CSV,
    DHASH_SUSPICIOUS_THRESHOLD,
    DecisionConflictError,
    DecisionValidationError,
    NON_FOOD_AUDIT_DIR,
    NON_FOOD_IMAGES_DIR,
    NON_FOOD_SOURCES_DIR,
    OOD_EVAL_25_CSV,
    OOD_IMAGES_25_DIR,
    PHASH_SUSPICIOUS_THRESHOLD,
    SEED,
    SHA256_HEX_RE,
    STAGING_CSV as WIKIMEDIA_STAGING_CSV,
    VALID_REVIEW_STATUSES,
    atomic_write_bytes,
    compute_dhash_64,
    compute_phash_64,
    file_sha256,
    hamming_distance_hex64,
    legacy_compat_image_hash,
    load_existing_project_hashes_and_ood_phashes,
    parse_iso8601_utc,
)

# ── Sabitler, Onaylanan 12 Sınıf ve Dosya Yolları ─────────────────────────────

APPROVED_12_CLASSES = [
    "kadayıf",
    "pide",
    "dondurma",
    "kaymak",
    "menemen",
    "künefe",
    "sütlaç",
    "kumpir",
    "cacık",
    "kokoreç",
    "poğaça",
    "sucuk",
]

TARGET_PER_SPLIT = 5
MIN_SHORT_EDGE_MOBILENET = 224
MIN_SHORT_EDGE_ORIENTATION_FREE = 256
MIN_LONG_EDGE_ORIENTATION_FREE = 320
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 2_000_000_000  # 2.0 GB toplam açık tar tavanı
MAX_WORKSPACE_OOD_NONFOOD_BYTES = 1_000_000_000  # 1.0 GB çalışma dizini OOD+non-food tavanı

APPROVED_GROUP_MODE = "creator_series"
SERIES_PHASH_LINK_THRESHOLD = 14
SERIES_DHASH_LINK_THRESHOLD = 10
FLICKR_NEARBY_PHOTO_ID_DELTA = 5_000_000

DEFAULT_LEZIZNET_ARCHIVE_PATH = Path.home() / "Downloads" / "1782763696129-LezizNet.tar.gz"
DEFAULT_FOOD5K_EXTERNAL_ARCHIVE_PATH = Path.home() / "Downloads" / "archive.zip"
EXPECTED_REAL_ARCHIVE_SHA256 = (
    "c8dfc30554819efc6b93d0efdd679c3a3b38be9cd31b2d479084ddd39345d69e"
)

LEZIZNET_DATA_DIR = DATA_DIR / "leziznet_ood"
LEZIZNET_DEV_IMAGES_DIR = LEZIZNET_DATA_DIR / "dev"
HYBRID_CAL_DIR = DATA_DIR / "hybrid_calibration"

LEZIZNET_DEV_STAGING_CSV = DEFAULT_DEV_STAGING_CSV
LEZIZNET_RESERVE_STATE_JSON = HYBRID_CAL_DIR / "leziznet_ood_reserve_state.json"
LEZIZNET_TEST_POOL_CSV = HYBRID_CAL_DIR / "leziznet_ood_test_reserve_pool.csv"

LEZIZNET_FINAL_DEV_CAL_CSV = HYBRID_CAL_DIR / "leziznet_ood_dev_cal.csv"
LEZIZNET_FINAL_DEV_VAL_CSV = HYBRID_CAL_DIR / "leziznet_ood_dev_val.csv"
LEZIZNET_FINAL_TEST_RESERVE_MANIFEST_CSV = (
    HYBRID_CAL_DIR / "leziznet_ood_test_reserve_manifest.csv"
)
LEZIZNET_REPORT_JSON = OUTPUTS_DIR / "leziznet_ood_report.json"

# Kumpir sınıfında ön analizle kanıtlanmış 2 açık hatalı etiket (tereyağı heykelleri)
KNOWN_EXPLICIT_MISLABELS: dict[tuple[str, str], str] = {
    ("kumpir", "ov_4efb9948-b6e.jpg"): (
        "explicit_mislabel:kumpir_tagged_butter_sculpture_I_title='The butter sculptures I'"
    ),
    ("kumpir", "ov_ec6b8324-94f.jpg"): (
        "explicit_mislabel:kumpir_tagged_butter_sculpture_II_title='The butter sculptures II'"
    ),
}

# Sucuk sınıfında açıkça cevizli sucuk / köme / pestil olarak etiketlenen tatlı varyantı kalıpları
SWEET_SUCUK_EXPLICIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cevizli_sucuk", re.compile(r"\bcevizli\s*sucuk\w*\b", re.IGNORECASE)),
    ("kome", re.compile(r"\bkome(?:si|ler|leri)?\b", re.IGNORECASE)),
    ("pestil", re.compile(r"\bpestil(?:i|ler|leri)?\b", re.IGNORECASE)),
    ("orcik", re.compile(r"\borcik\b", re.IGNORECASE)),
    ("churchkhela", re.compile(r"\bchurchkhela\b", re.IGNORECASE)),
)


def detect_explicit_exclusion_reason(
    food_name: str,
    filename: str,
    meta: dict[str, str],
) -> tuple[str, str] | None:
    """
    Açıkça hatalı etiket olduğu kanıtlanmış kayıtları (`kumpir` tereyağı heykelleri) ve
    `sucuk` sınıfında açıkça `cevizli sucuk`, `köme`, `pestil` (ve eşanlamlı `orcik`/`churchkhela`)
    olarak etiketlenmiş tatlı üzüm şırası varyantlarını gerekçeli biçimde hariç tutar.
    Belirsiz örnekleri (başlıksız, 'afyon', 'Flammkuchen with sucuk' vb.) otomatik elemez;
    insan incelemesine bırakır.
    """
    known = KNOWN_EXPLICIT_MISLABELS.get((food_name, filename))
    if known is not None:
        return ("explicit_known_mislabel", known)

    if food_name == "sucuk":
        matched_terms: list[str] = []
        matched_fields: list[str] = []
        for field_name in ("title", "description", "flickr_tags"):
            raw_val = (meta.get(field_name) or "").strip()
            if not raw_val:
                continue
            norm_val = normalize_food_label(raw_val)
            if not norm_val:
                continue
            field_hits = [
                label
                for label, pat in SWEET_SUCUK_EXPLICIT_PATTERNS
                if pat.search(norm_val) is not None
            ]
            if field_hits:
                matched_fields.append(field_name)
                for h in field_hits:
                    if h not in matched_terms:
                        matched_terms.append(h)
        if matched_terms:
            raw_title = (meta.get("title") or "").strip()
            reason = (
                f"explicit_sweet_sucuk_variant:terms={','.join(matched_terms)};"
                f"fields={','.join(matched_fields)};title={raw_title!r}"
            )
            return ("explicit_sweet_sucuk_variant", reason)

    return None

HTTP_URL_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
FLICKR_PHOTO_URL_RE = re.compile(r"flickr\.com/photos/[^/]+/(\d+)", re.IGNORECASE)

REQUIRED_METADATA_FIELDS = (
    "filepath",
    "filename",
    "source",
    "source_id",
    "creator",
    "source_url",
    "license",
    "license_url",
)

LEZIZNET_DECISION_REQUIRED_COLUMNS = [
    "record_id",
    "food_name",
    "target_split",
    "review_status",
    "review_reason",
    "reviewer_note",
    "rgb_sha256",
    "updated_at",
]

DEV_STAGING_CSV_COLUMNS = [
    "record_id",
    "food_name",
    "class_slug",
    "target_split",
    "calibration_split",
    "split_type",
    "ood_type",
    "group_mode",
    "group_id",
    "source_dataset",
    "archive_member_path",
    "original_filename",
    "source",
    "origin_scrape",
    "source_id",
    "creator",
    "normalized_creator",
    "source_url",
    "license",
    "license_url",
    "title",
    "food_name_source",
    "food_score",
    "attention_flags",
    "width",
    "height",
    "image_path",
    "original_sha256",
    "rgb_sha256",
    "compat_rgb_sha256",
    "phash_64",
    "dhash_64",
    "review_status",
    "review_reason",
    "reviewer_note",
    "reviewed_at_utc",
]

TEST_RESERVE_CSV_COLUMNS = [
    "record_id",
    "pool_role",
    "food_name",
    "class_slug",
    "target_split",
    "split_type",
    "ood_type",
    "group_mode",
    "group_id",
    "source_dataset",
    "archive_member_path",
    "original_filename",
    "source",
    "origin_scrape",
    "source_id",
    "creator",
    "normalized_creator",
    "source_url",
    "license",
    "license_url",
    "title",
    "food_name_source",
    "food_score",
    "attention_flags",
    "width",
    "height",
    "original_sha256",
    "compat_rgb_sha256",
    "phash_64",
    "dhash_64",
    "review_status",
    "phase5_verification_note",
]

FINAL_DEV_CSV_COLUMNS = [
    "record_id",
    "calibration_split",
    "split_type",
    "ood_type",
    "label",
    "class_slug",
    "group_mode",
    "group_id",
    "source_dataset",
    "archive_member_path",
    "source",
    "source_id",
    "creator",
    "source_url",
    "license",
    "license_url",
    "title",
    "food_score",
    "image_path",
    "width",
    "height",
    "original_sha256",
    "compat_rgb_sha256",
    "phash_64",
    "dhash_64",
    "review_status",
    "reviewed_at_utc",
]

PROTECTED_10_CSVS = [
    CLEAN_TRAIN_25_CSV,
    CLEAN_EVAL_25_CSV,
    OOD_EVAL_25_CSV,
    DEV_CAL_CSV,
    DEV_VAL_CSV,
    WIKIMEDIA_STAGING_CSV,
    FOOD5K_STAGING_CSV,
    FOOD5K_DEV_CAL_CSV,
    FOOD5K_DEV_VAL_CSV,
    WIKIMEDIA_DEV_49_CSV,
]


# ── Özel İstisnalar ───────────────────────────────────────────────────────────


class ArchiveIntegrityError(ValueError):
    """Arşiv SHA-256 uyuşmazlığı veya eksik metadata.tsv durumunda fırlatılır."""


class TarSecurityError(ValueError):
    """Tar arşivinde path traversal, symlink, hardlink veya boyut ihlali olduğunda fırlatılır."""


class GroupSplitInfeasibleError(RuntimeError):
    """Grup bazlı 3'lü ayrım kuralı gevşetilmeden hedef sayı sağlanamadığında fırlatılır."""


class InsufficientCandidatesError(RuntimeError):
    """Bir sınıf veya bölümde hedef kotayı karşılayacak yeterli aday kalmadığında fırlatılır."""


class FinalizationGateError(RuntimeError):
    """Manuel inceleme onayı tamamlanmadan finalize çağrıldığında fırlatılır."""


# ── Birleşik Disk Kullanımı Ölçümü ve Bütçe Kontrolü ─────────────────────────


def measure_combined_disk_usage(
    *,
    archive_path: Path | None = None,
    food5k_archive_path: Path | None = DEFAULT_FOOD5K_EXTERNAL_ARCHIVE_PATH,
    extra_workspace_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """
    Çalışma dizinindeki tüm OOD + Non-Food + LezizNet dosyalarının ve harici arşivlerin
    (hem Food-5K `archive.zip` hem LezizNet `.tar.gz`) gerçek disk kullanımını tekilleştirerek ölçer.
    Mevcut 1 GB disk bütçesi sınırlarını değiştirmez.
    """
    seen_workspace: set[Path] = set()
    workspace_by_component: dict[str, int] = {}

    component_specs: list[tuple[str, Path]] = [
        ("ood_images_25", OOD_IMAGES_25_DIR),
        ("wikimedia_non_food_images", NON_FOOD_IMAGES_DIR),
        ("food5k_non_food_images", FOOD5K_IMAGES_DIR),
        ("non_food_sources", NON_FOOD_SOURCES_DIR),
        ("non_food_audit_outputs", NON_FOOD_AUDIT_DIR),
        ("leziznet_ood_data", LEZIZNET_DATA_DIR),
        ("leziznet_ood_audit_outputs", DEFAULT_AUDIT_DIR),
    ]

    for comp_name, folder in component_specs:
        comp_bytes = 0
        if folder.is_dir():
            for p in folder.rglob("*"):
                if p.is_file():
                    rp = p.resolve()
                    if rp not in seen_workspace:
                        seen_workspace.add(rp)
                        comp_bytes += rp.stat().st_size
        workspace_by_component[comp_name] = comp_bytes

    nonfood_index_files = [
        WIKIMEDIA_STAGING_CSV,
        FOOD5K_STAGING_CSV,
        FOOD5K_DEV_CAL_CSV,
        FOOD5K_DEV_VAL_CSV,
        WIKIMEDIA_DEV_49_CSV,
    ]
    leziznet_index_files = [
        LEZIZNET_DEV_STAGING_CSV,
        LEZIZNET_RESERVE_STATE_JSON,
        LEZIZNET_TEST_POOL_CSV,
        LEZIZNET_FINAL_DEV_CAL_CSV,
        LEZIZNET_FINAL_DEV_VAL_CSV,
        LEZIZNET_FINAL_TEST_RESERVE_MANIFEST_CSV,
        LEZIZNET_REPORT_JSON,
    ]
    csv_and_reports = list(nonfood_index_files) + list(leziznet_index_files)
    if extra_workspace_paths:
        csv_and_reports.extend(extra_workspace_paths)

    nonfood_index_set = {p.resolve() for p in nonfood_index_files if p.exists()}
    nonfood_meta_bytes = 0
    meta_bytes = 0
    for item in csv_and_reports:
        if item.is_dir():
            for p in item.rglob("*"):
                if p.is_file():
                    rp = p.resolve()
                    if rp not in seen_workspace:
                        seen_workspace.add(rp)
                        sz = rp.stat().st_size
                        meta_bytes += sz
                        if rp in nonfood_index_set:
                            nonfood_meta_bytes += sz
        elif item.is_file():
            rp = item.resolve()
            if rp not in seen_workspace:
                seen_workspace.add(rp)
                sz = rp.stat().st_size
                meta_bytes += sz
                if rp in nonfood_index_set:
                    nonfood_meta_bytes += sz
    workspace_by_component["indexes_and_reports"] = meta_bytes

    workspace_total = sum(workspace_by_component.values())
    leziznet_workspace_only = (
        workspace_by_component["leziznet_ood_data"]
        + workspace_by_component["leziznet_ood_audit_outputs"]
    )
    nonfood_4a2_workspace_only = (
        workspace_by_component["wikimedia_non_food_images"]
        + workspace_by_component["food5k_non_food_images"]
        + workspace_by_component["non_food_sources"]
        + workspace_by_component["non_food_audit_outputs"]
        + nonfood_meta_bytes
    )

    seen_external: set[Path] = set()
    external_access_errors: dict[str, str] = {}

    def _external_size(label: str, path: Path | None) -> int:
        if path is None:
            return 0
        try:
            if not path.is_file():
                return 0
            rp = path.resolve()
            if rp in seen_workspace or rp in seen_external:
                return 0
            seen_external.add(rp)
            return rp.stat().st_size
        except OSError as exc:
            external_access_errors[label] = f"{type(exc).__name__}: {exc}"
            return 0

    external_food5k_bytes = _external_size("food5k_archive", food5k_archive_path)
    external_leziznet_bytes = _external_size("leziznet_archive", archive_path)

    nonfood_4a2_with_food5k_zip = nonfood_4a2_workspace_only + external_food5k_bytes
    grand_total_all = workspace_total + external_food5k_bytes + external_leziznet_bytes

    return {
        "workspace_components_bytes": workspace_by_component,
        "leziznet_workspace_bytes": leziznet_workspace_only,
        "leziznet_workspace_mb": round(leziznet_workspace_only / (1024 * 1024), 2),
        "nonfood_4a2_workspace_bytes": nonfood_4a2_workspace_only,
        "nonfood_4a2_budget_with_food5k_archive_bytes": nonfood_4a2_with_food5k_zip,
        "nonfood_4a2_budget_with_food5k_archive_mb": round(
            nonfood_4a2_with_food5k_zip / (1024 * 1024), 2
        ),
        "workspace_ood_and_nonfood_total_bytes": workspace_total,
        "workspace_ood_and_nonfood_total_mb": round(workspace_total / (1024 * 1024), 2),
        "workspace_budget_limit_bytes": MAX_WORKSPACE_OOD_NONFOOD_BYTES,
        "external_food5k_archive_bytes": external_food5k_bytes,
        "external_food5k_archive_mb": round(external_food5k_bytes / (1024 * 1024), 2),
        "external_leziznet_archive_bytes": external_leziznet_bytes,
        "external_leziznet_archive_mb": round(external_leziznet_bytes / (1024 * 1024), 2),
        "combined_including_leziznet_archive_bytes": workspace_total + external_leziznet_bytes,
        "combined_including_leziznet_archive_mb": round(
            (workspace_total + external_leziznet_bytes) / (1024 * 1024), 2
        ),
        "grand_total_including_both_external_archives_bytes": grand_total_all,
        "grand_total_including_both_external_archives_mb": round(
            grand_total_all / (1024 * 1024), 2
        ),
        "external_archive_access_errors": external_access_errors,
    }


def enforce_workspace_disk_budget(
    additional_bytes: int = 0,
    *,
    workspace_budget_limit: int = MAX_WORKSPACE_OOD_NONFOOD_BYTES,
    extra_workspace_paths: list[Path] | None = None,
) -> dict[str, Any]:
    # Çalışma dizini bütçesi harici arşivleri kapsamaz; harici dosyalara erişilmez.
    usage = measure_combined_disk_usage(
        archive_path=None,
        food5k_archive_path=None,
        extra_workspace_paths=extra_workspace_paths,
    )
    used = usage["workspace_ood_and_nonfood_total_bytes"]
    if used + additional_bytes > workspace_budget_limit:
        raise RuntimeError(
            f"Çalışma dizini OOD/non-food disk bütçesi aşıldı: mevcut={used:,} bayt, "
            f"ek={additional_bytes:,} bayt, sınır={workspace_budget_limit:,} bayt."
        )
    return usage


# ── Erişilebilir Mevcut Proje Hash Havuzlarının Salt Okunur Yüklenmesi ────────


def load_accessible_project_hashes(
    *,
    known_sha_override: set[str] | None = None,
    perceptual_refs_override: list[dict[str, str]] | None = None,
) -> tuple[set[str], list[dict[str, str]], dict[str, int]]:
    """
    Korunan bağımsız test kümelerini (TurkishFoods-25 test Arrow ve Food-5K evaluation)
    KESİNLİKLE açmadan mevcut tüm erişilebilir CSV SHA-256 ve pHash/dHash kayıtlarını yükler.
    """
    if known_sha_override is not None and perceptual_refs_override is not None:
        return (
            set(known_sha_override),
            list(perceptual_refs_override),
            {"override_sha_count": len(known_sha_override)},
        )

    by_split, all_shas, ood_perceptual = load_existing_project_hashes_and_ood_phashes()
    pool_counts = {k: len(v) for k, v in by_split.items()}
    union_shas = set(all_shas)
    perceptual_refs = list(ood_perceptual)

    for pool_name, csv_path in (
        ("wikimedia_non_food_staging", WIKIMEDIA_STAGING_CSV),
        ("food5k_non_food_staging", FOOD5K_STAGING_CSV),
    ):
        cnt = 0
        if csv_path.is_file():
            with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    for col in ("original_sha256", "rgb_sha256", "compat_rgb_sha256"):
                        val = (row.get(col) or "").strip().lower()
                        if len(val) == 64:
                            union_shas.add(val)
                            cnt += 1
                    ph = (row.get("phash_64") or "").strip().lower()
                    dh = (row.get("dhash_64") or "").strip().lower()
                    if len(ph) == 16 and len(dh) == 16:
                        perceptual_refs.append(
                            {
                                "ref_id": f"{pool_name}:{row.get('record_id', '')}",
                                "phash_64": ph,
                                "dhash_64": dh,
                            }
                        )
        pool_counts[pool_name] = cnt

    return union_shas, perceptual_refs, pool_counts


# ── Tar Arşiv Güvenliği ve Bellek İçi Akış Doğrulaması ───────────────────────


def verify_archive_sha256(archive_path: Path, expected_sha256: str | None) -> str:
    if not archive_path.is_file():
        raise FileNotFoundError(f"LezizNet arşivi bulunamadı: {archive_path}")
    actual = file_sha256(archive_path)
    if expected_sha256 is not None:
        exp_clean = expected_sha256.strip().lower()
        if not SHA256_HEX_RE.match(exp_clean):
            raise ValueError(f"Geçersiz beklenen arşiv SHA-256 formatı: {expected_sha256!r}")
        if actual != exp_clean:
            raise ArchiveIntegrityError(
                f"LezizNet arşiv SHA-256 doğrulaması başarısız! "
                f"beklenen={exp_clean}, hesaplanan={actual}"
            )
    return actual


def validate_tar_member_safety(member: tarfile.TarInfo) -> str:
    """Tar üyesini path traversal, mutlak yol, symlink, hardlink ve özel aygıtlara karşı denetler."""
    raw_name = member.name
    if not raw_name or "\x00" in raw_name:
        raise TarSecurityError("empty_or_null_byte_tar_path")
    if "\\" in raw_name or ":" in raw_name:
        raise TarSecurityError(f"backslash_or_drive_in_tar_path:{raw_name!r}")
    if raw_name.startswith("/"):
        raise TarSecurityError(f"absolute_tar_path:{raw_name!r}")

    parts = [p for p in raw_name.split("/") if p != ""]
    if any(p == ".." for p in parts):
        raise TarSecurityError(f"path_traversal_in_tar:{raw_name!r}")

    norm = posixpath.normpath(raw_name)
    if norm.startswith("..") or norm.startswith("/"):
        raise TarSecurityError(f"normalized_escape_in_tar:{raw_name!r}")

    if member.issym():
        raise TarSecurityError(f"symlink_tar_member:{raw_name!r}")
    if member.islnk():
        raise TarSecurityError(f"hardlink_tar_member:{raw_name!r}")
    if not (member.isfile() or member.isdir()):
        raise TarSecurityError(f"special_device_or_fifo_tar_member:{raw_name!r}")

    if member.isfile():
        if member.size < 0 or member.size > MAX_FILE_SIZE_BYTES:
            raise TarSecurityError(f"tar_member_size_out_of_bounds:{raw_name}:{member.size}")

    return norm


def read_tar_member_bytes_bounded(tf: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    """`extractfile(...).read()` akışını beyan edilen boyut ve 10 MB tavanıyla güvenli okur."""
    fobj = tf.extractfile(member)
    if fobj is None:
        raise TarSecurityError(f"cannot_extract_regular_member:{member.name!r}")
    hard_cap = min(MAX_FILE_SIZE_BYTES, max(member.size, 0) + 1)
    data = fobj.read(hard_cap + 1)
    if len(data) > MAX_FILE_SIZE_BYTES or len(data) > max(member.size, 0):
        raise TarSecurityError(f"tar_stream_exceeded_declared_or_max_size:{member.name!r}")
    return data


# ── Görsel Doğrulama, İnceleme Dikkat Bayrakları ve Grup Çıkarımı ─────────────


def _build_id25_alias_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for cls25, aliases in RAW_CLASS_ALIASES.items():
        for al in aliases:
            out[normalize_food_label(al)] = cls25
    return out


_ID25_ALIAS_MAP = _build_id25_alias_map()


def compute_attention_flags(meta: dict[str, str], food_score: float) -> list[str]:
    """
    Otomatik onay vermeden insan incelemesinde dikkat edilmesi gereken üretim aşaması,
    çoklu yemek, çok anlamlı varyant (örn. cevizli sucuk) ve mahremiyet sinyallerini işaretler.
    """
    cls = (meta.get("food_name") or "").strip()
    title = (meta.get("title") or "").strip()
    desc = (meta.get("description") or "").strip()
    ftags = (meta.get("flickr_tags") or "").strip()
    ctags = (meta.get("clarifai_tags") or "").strip()

    norm_td = f" {normalize_food_label(title + ' ' + desc)} "
    norm_all = f" {normalize_food_label(title + ' ' + desc + ' ' + ftags + ' ' + ctags)} "
    flags: list[str] = []

    prod_tokens = (
        " preparation ",
        " production ",
        " preparing ",
        " making ",
        " yapimi ",
        " stall ",
        " tezgah ",
        " makinasinda ",
        " pre cooked ",
        " ingredients ",
        " food industry ",
    )
    if any(tok in norm_td for tok in prod_tokens):
        flags.append("uretim_veya_hazirlik_asamasi")

    if cls == "sucuk" and any(tok in norm_td for tok in (" cevizli sucuk", " pestil", " kome")):
        flags.append("cevizli_sucuk_tatli_varyanti")

    multi_tokens = (
        " and ",
        " with ",
        " ve ",
        " other turkish desserts ",
        " breakfast ",
        " kahvalti ",
        " flammkuchen ",
        " pastrami ",
        " kavurma ",
        " potifur ",
        " coban salata ",
        " corek or pogaca ",
    )
    # `sucuk with eggs` / `sucuk ve yumurta` sucuklu yumurta olduğundan ayrı not düşülür
    if any(tok in norm_td for tok in multi_tokens):
        if cls == "sucuk" and any(
            e_tok in norm_td for e_tok in (" egg", " eggs ", " yumurta ")
        ):
            flags.append("sucuklu_yumurta_sunumu")
        else:
            flags.append("coklu_yemek_veya_eslikci_kontrolu")

    mentioned_25 = sorted(
        {c25 for al, c25 in _ID25_ALIAS_MAP.items() if f" {al} " in norm_all}
    )
    if mentioned_25:
        flags.append(f"id25_terim_gecisi:{'+'.join(mentioned_25)}")

    privacy_tokens = (
        " person ",
        " people ",
        " portrait ",
        " face ",
        " child ",
        " kid ",
        " vendor ",
        " seller ",
        " party ",
    )
    if any(tok in norm_all for tok in privacy_tokens):
        flags.append("insan_veya_mahremiyet_kontrolu")

    if not title:
        flags.append("basliksiz_gorsel_icerik_kontrolu")

    if food_score < 0.80:
        flags.append(f"dusuk_food_score:{food_score:.2f}")

    return flags


def normalize_creator_identity(raw_creator: str) -> str:
    """Aynı fotoğrafçının farklı Wikimedia/Flickr imza varyantlarını kanonikleştirir."""
    c = (raw_creator or "").strip()
    m_assumed = re.search(
        r"no machine-readable author provided\.\s*(.+?)\s+assumed",
        c,
        flags=re.IGNORECASE,
    )
    if m_assumed:
        c = m_assumed.group(1)
    c = re.sub(r"^user\s*:\s*", "", c, flags=re.IGNORECASE)
    c = re.sub(r"\s+photographer\s*$", "", c, flags=re.IGNORECASE)
    c = re.sub(r"\s+from\s+.+$", "", c, flags=re.IGNORECASE)
    norm = normalize_food_label(c)
    return norm or "unknown_creator"


def derive_series_title_stem(norm_creator: str, raw_title: str) -> str:
    t = (raw_title or "").strip()
    if t.lower().startswith("file:"):
        t = t[5:]
    t = re.sub(r"\.(jpg|jpeg|png|webp)$", "", t, flags=re.IGNORECASE).strip()
    t = re.sub(r"\(\d{5,}\)\s*$", "", t).strip()
    t = re.sub(
        r"(?:\s+series\s+[a-z])?(?:\s+in\s+\d{4})?[\s_#-]+(?:\d{1,3}|[ivx]{1,4})\s*$",
        "",
        t,
        flags=re.IGNORECASE,
    ).strip()
    norm_t = normalize_food_label(t)
    if not norm_t:
        return f"{norm_creator}::__untitled_batch__"
    return f"{norm_creator}::{norm_t}"


def extract_flickr_photo_id(source_url: str) -> int | None:
    m = FLICKR_PHOTO_URL_RE.search(source_url or "")
    return int(m.group(1)) if m else None


def validate_leziznet_image_in_memory(raw_bytes: bytes, declared_ext: str) -> dict[str, Any]:
    """
    Görsel baytlarını gerçek backend `validate_and_process_image` fonksiyonuyla ve yön bağımsız
    224 px + 256×320 çözünürlük kurallarıyla bellekte doğrular.
    """
    ext_map = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
    expected_fmt = ext_map.get(declared_ext.lower())
    if expected_fmt not in ALLOWED_PILLOW_FORMATS:
        raise ValueError(f"unsupported_extension:{declared_ext}")

    backend_res = validate_and_process_image(raw_bytes, expected_format=expected_fmt, max_size=1024)
    if backend_res.error or not backend_res.processed_data:
        err_msg = backend_res.error or "empty"
        if "25 megapiksel" in err_msg or "piksel boyutları güvenlik" in err_msg:
            raise ValueError(f"pixel_bomb_exceeds_25mp:{err_msg}")
        raise ValueError(f"backend_validation_rejected:{err_msg}")

    original_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        with Image.open(io.BytesIO(raw_bytes)) as raw_img:
            raw_img.load()
            if getattr(raw_img, "is_animated", False) or getattr(raw_img, "n_frames", 1) > 1:
                raise ValueError("animated_image_rejected")
            compat_rgb_sha256 = legacy_compat_image_hash(raw_img)
            oriented = ImageOps.exif_transpose(raw_img)
            w, h = oriented.size
            short_edge = min(w, h)
            long_edge = max(w, h)
            if short_edge < MIN_SHORT_EDGE_MOBILENET:
                if oriented is not raw_img:
                    oriented.close()
                raise ValueError(f"low_resolution_short_lt_224:{w}x{h}")
            if (
                short_edge < MIN_SHORT_EDGE_ORIENTATION_FREE
                or long_edge < MIN_LONG_EDGE_ORIENTATION_FREE
            ):
                if oriented is not raw_img:
                    oriented.close()
                raise ValueError(f"low_resolution_lt_256x320:{w}x{h}")

            rgb_im = oriented.convert("RGB")
            phash_64 = compute_phash_64(rgb_im)
            dhash_64 = compute_dhash_64(rgb_im)
            rgb_im.close()
            if oriented is not raw_img:
                oriented.close()
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"corrupt_image_decode:{exc}") from exc

    return {
        "width": w,
        "height": h,
        "short_edge": short_edge,
        "long_edge": long_edge,
        "original_sha256": original_sha256,
        "compat_rgb_sha256": compat_rgb_sha256,
        "phash_64": phash_64,
        "dhash_64": dhash_64,
    }


# ── Küresel (12 Sınıf Arası) Çekim Serisi Gruplama ve Tam 3'lü Ayrım Çözücüsü ──


def build_global_series_groups(
    by_class: dict[str, list[dict[str, Any]]],
    *,
    approved_classes: list[str] = APPROVED_12_CLASSES,
    group_mode: str = APPROVED_GROUP_MODE,
) -> list[dict[str, Any]]:
    """
    12 sınıfın TAMAMINDAKİ uygun adayları tek bir küresel havuzda birleştirerek
    `creator_series` çekim serisi gruplarını oluşturur (`creator_strict` desteklenmez).
    Aynı fotoğrafçının aynı çekim serisine ait görseller farklı yemek sınıflarında
    (`food_name`) yer alsa dahi aynı küresel `group_id` (`series::<creator>::gNNN`)
    altında kilitlenir.
    """
    if group_mode != APPROVED_GROUP_MODE:
        raise ValueError(
            f"Yalnızca onaylanan '{APPROVED_GROUP_MODE}' grup ayrımı desteklenmektedir "
            f"(verilen: {group_mode!r}); 'creator_strict' kullanılmaz."
        )

    all_candidates: list[dict[str, Any]] = []
    for cls_name in approved_classes:
        all_candidates.extend(by_class.get(cls_name, []))

    ordered = sorted(
        all_candidates,
        key=lambda c: (c["normalized_creator"], c["food_name"], c["meta"]["filename"]),
    )
    n = len(ordered)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    stems = [
        derive_series_title_stem(c["normalized_creator"], c["meta"].get("title", ""))
        for c in ordered
    ]
    flickr_ids = [extract_flickr_photo_id(c["meta"].get("source_url", "")) for c in ordered]

    # Aynı fotoğrafçıya ait adaylar arasında tüm 12 sınıf boyunca çekim serisi bağlarını kur
    indices_by_creator: dict[str, list[int]] = defaultdict(list)
    for idx, cand in enumerate(ordered):
        indices_by_creator[cand["normalized_creator"]].append(idx)

    for idxs in indices_by_creator.values():
        m_len = len(idxs)
        for a_pos in range(m_len):
            i = idxs[a_pos]
            ci = ordered[i]
            for b_pos in range(a_pos + 1, m_len):
                j = idxs[b_pos]
                cj = ordered[j]
                same_stem = stems[i] == stems[j]
                close_flickr = (
                    flickr_ids[i] is not None
                    and flickr_ids[j] is not None
                    and abs(flickr_ids[i] - flickr_ids[j]) <= FLICKR_NEARBY_PHOTO_ID_DELTA
                )
                p_dist = hamming_distance_hex64(
                    ci["image_info"]["phash_64"], cj["image_info"]["phash_64"]
                )
                d_dist = hamming_distance_hex64(
                    ci["image_info"]["dhash_64"], cj["image_info"]["dhash_64"]
                )
                close_visual = (
                    p_dist <= SERIES_PHASH_LINK_THRESHOLD
                    or d_dist <= SERIES_DHASH_LINK_THRESHOLD
                )
                if same_stem or close_flickr or close_visual:
                    union(i, j)

    raw_clusters: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, cand in enumerate(ordered):
        raw_clusters[find(idx)].append(cand)

    sorted_clusters = sorted(
        raw_clusters.values(),
        key=lambda cl: (
            cl[0]["normalized_creator"],
            cl[0]["food_name"],
            cl[0]["meta"]["filename"],
        ),
    )

    global_groups: list[dict[str, Any]] = []
    per_creator_seq: Counter[str] = Counter()
    for members in sorted_clusters:
        cr = members[0]["normalized_creator"]
        per_creator_seq[cr] += 1
        gid = f"series::{cr}::g{per_creator_seq[cr]:03d}"
        by_cls_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for m in members:
            m["group_id"] = gid
            by_cls_members[m["food_name"]].append(m)
        global_groups.append(
            {
                "group_id": gid,
                "creator": cr,
                "members": members,
                "by_class": dict(by_cls_members),
                "is_cross_class": len(by_cls_members) > 1,
            }
        )

    return global_groups


def _solve_local_class_dp(
    cls_name: str,
    local_groups: list[dict[str, Any]],
    *,
    seed: int,
) -> tuple[
    list[dict[str, Any]],
    int,
    set[tuple[int, int]],
    list[dict[tuple[int, int], tuple[tuple[int, int], int]]],
]:
    def _group_tiebreak(g: dict[str, Any]) -> str:
        return hashlib.sha256(f"{seed}:{cls_name}:{g['group_id']}".encode("utf-8")).hexdigest()

    ordered_local = sorted(
        local_groups,
        key=lambda g: (-len(g["by_class"][cls_name]), _group_tiebreak(g)),
    )
    local_total = sum(len(g["by_class"][cls_name]) for g in ordered_local)
    dp_layers: list[dict[tuple[int, int], tuple[tuple[int, int], int]]] = []
    reachable: set[tuple[int, int]] = {(0, 0)}

    for g in ordered_local:
        g_sz = len(g["by_class"][cls_name])
        layer: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
        for s_cal, s_val in sorted(reachable):
            for bin_idx, nxt_state in (
                (0, (s_cal + g_sz, s_val)),
                (1, (s_cal, s_val + g_sz)),
                (2, (s_cal, s_val)),
            ):
                if nxt_state not in layer:
                    layer[nxt_state] = ((s_cal, s_val), bin_idx)
        dp_layers.append(layer)
        reachable = set(layer.keys())

    return ordered_local, local_total, reachable, dp_layers


def partition_global_groups_3way(
    by_class: dict[str, list[dict[str, Any]]],
    *,
    approved_classes: list[str] = APPROVED_12_CLASSES,
    target_per_split: int = TARGET_PER_SPLIT,
    group_mode: str = APPROVED_GROUP_MODE,
    seed: int = SEED,
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """
    12 sınıfın tamamında küresel `creator_series` gruplarını tam (exact) çözücü ile
    `dev_cal`, `dev_val` ve `test_reserve` bölümlerine ayırır:
      - Sınıflar arası ortak çekim serileri (`is_cross_class == True`) dahil HİÇBİR çekim
        serisi bölümler arasında parçalanmaz.
      - Herhangi bir sınıfta hedef (`>= target_per_split`) sağlanamazsa kural sessizce
        gevşetilmez; `GroupSplitInfeasibleError` fırlatılarak durulur.
    """
    for cls_name in approved_classes:
        cnt = len(by_class.get(cls_name, []))
        if cnt < 3 * target_per_split:
            raise InsufficientCandidatesError(
                f"Sınıf '{cls_name}': teknik olarak uygun toplam aday ({cnt}), "
                f"3 × {target_per_split} = {3 * target_per_split} hedefinin altında!"
            )

    global_groups = build_global_series_groups(
        by_class,
        approved_classes=approved_classes,
        group_mode=group_mode,
    )

    shared_groups = [g for g in global_groups if g["is_cross_class"]]
    local_groups_by_class: dict[str, list[dict[str, Any]]] = {c: [] for c in approved_classes}
    for g in global_groups:
        if not g["is_cross_class"]:
            only_cls = next(iter(g["by_class"].keys()))
            local_groups_by_class[only_cls].append(g)

    # Her sınıfın tek-sınıflı (yerel) grupları için tam 3'lü DP tablolarını hazırla
    local_dp_by_class: dict[str, Any] = {}
    for cls_name in approved_classes:
        ordered_local, local_total, reachable, dp_layers = _solve_local_class_dp(
            cls_name, local_groups_by_class[cls_name], seed=seed
        )
        local_dp_by_class[cls_name] = {
            "ordered_local": ordered_local,
            "local_total": local_total,
            "reachable": sorted(reachable),
            "dp_layers": dp_layers,
        }

        # Eğer bu sınıfın hiç ortak (cross-class) grubu yoksa tek başına yapılabilirliğini hemen doğrula
        touches_shared = any(cls_name in sg["by_class"] for sg in shared_groups)
        if not touches_shared:
            has_valid = any(
                l_cal >= target_per_split
                and l_val >= target_per_split
                and (local_total - l_cal - l_val) >= target_per_split
                for l_cal, l_val in reachable
            )
            if not has_valid:
                sizes_desc = sorted(
                    [len(g["by_class"][cls_name]) for g in ordered_local], reverse=True
                )
                raise GroupSplitInfeasibleError(
                    f"GRUP AYRIMI NEDENİYLE HEDEF SAĞLANAMADI (sınıf='{cls_name}', "
                    f"group_mode='{group_mode}'): Toplam {local_total} uygun aday "
                    f"{len(ordered_local)} bölünmez seriye ayrıldı (en büyük seriler: "
                    f"{sizes_desc[:8]}), ancak hiçbir seri bölünmeden "
                    f"dev_cal>={target_per_split}, dev_val>={target_per_split}, "
                    f"test_reserve>={target_per_split} koşulunu sağlayan ayrım yoktur."
                )

    shared_groups.sort(
        key=lambda g: (
            -len(g["members"]),
            hashlib.sha256(f"{seed}:shared:{g['group_id']}".encode("utf-8")).hexdigest(),
        )
    )

    n_shared = len(shared_groups)
    rem_shared_after: list[dict[str, int]] = [
        {c: 0 for c in approved_classes} for _ in range(n_shared + 1)
    ]
    for idx in range(n_shared - 1, -1, -1):
        for c in approved_classes:
            rem_shared_after[idx][c] = rem_shared_after[idx + 1][c] + len(
                shared_groups[idx]["by_class"].get(c, [])
            )

    def _best_local_terminal_for_class(
        cls_name: str, sh_counts: tuple[int, int, int]
    ) -> tuple[tuple[int, int, int, int], tuple[int, int]] | None:
        info = local_dp_by_class[cls_name]
        loc_tot = info["local_total"]
        best_obj: tuple[int, int, int, int] | None = None
        best_lstate: tuple[int, int] | None = None
        for l_cal, l_val in info["reachable"]:
            l_tst = loc_tot - l_cal - l_val
            t_cal = sh_counts[0] + l_cal
            t_val = sh_counts[1] + l_val
            t_tst = sh_counts[2] + l_tst
            if t_cal >= target_per_split and t_val >= target_per_split and t_tst >= target_per_split:
                t = (t_cal, t_val, t_tst)
                obj = (max(t) - min(t), -min(t[0], t[1]), -t[0], -t[1])
                if best_obj is None or obj < best_obj:
                    best_obj = obj
                    best_lstate = (l_cal, l_val)
        if best_obj is None or best_lstate is None:
            return None
        return best_obj, best_lstate

    def _can_still_satisfy_class(
        cls_name: str, sh_counts: tuple[int, int, int], rem_add: int
    ) -> bool:
        info = local_dp_by_class[cls_name]
        loc_tot = info["local_total"]
        for l_cal, l_val in info["reachable"]:
            l_tst = loc_tot - l_cal - l_val
            need_cal = max(0, target_per_split - (sh_counts[0] + l_cal))
            need_val = max(0, target_per_split - (sh_counts[1] + l_val))
            need_tst = max(0, target_per_split - (sh_counts[2] + l_tst))
            if need_cal + need_val + need_tst <= rem_add:
                return True
        return False

    cur_shared_counts: dict[str, list[int]] = {c: [0, 0, 0] for c in approved_classes}
    cur_shared_bins: list[int] = [0] * n_shared
    best_global_score: tuple[int, int, int, int] | None = None
    best_shared_bins: list[int] | None = None
    best_local_states: dict[str, tuple[int, int]] | None = None

    def _backtrack_shared(depth: int) -> None:
        nonlocal best_global_score, best_shared_bins, best_local_states
        if depth == n_shared:
            agg = [0, 0, 0, 0]
            chosen_locals: dict[str, tuple[int, int]] = {}
            for c in approved_classes:
                sc = (
                    cur_shared_counts[c][0],
                    cur_shared_counts[c][1],
                    cur_shared_counts[c][2],
                )
                res = _best_local_terminal_for_class(c, sc)
                if res is None:
                    return
                c_obj, c_lstate = res
                for k in range(4):
                    agg[k] += c_obj[k]
                chosen_locals[c] = c_lstate
            cand_score = (agg[0], agg[1], agg[2], agg[3])
            if best_global_score is None or cand_score < best_global_score:
                best_global_score = cand_score
                best_shared_bins = list(cur_shared_bins)
                best_local_states = chosen_locals
            return

        sg = shared_groups[depth]
        touched = list(sg["by_class"].keys())
        for b_idx in (0, 1, 2):
            cur_shared_bins[depth] = b_idx
            for c in touched:
                cur_shared_counts[c][b_idx] += len(sg["by_class"][c])

            feasible = True
            for c in touched:
                sc = (
                    cur_shared_counts[c][0],
                    cur_shared_counts[c][1],
                    cur_shared_counts[c][2],
                )
                if not _can_still_satisfy_class(c, sc, rem_shared_after[depth + 1][c]):
                    feasible = False
                    break

            if feasible:
                _backtrack_shared(depth + 1)

            for c in touched:
                cur_shared_counts[c][b_idx] -= len(sg["by_class"][c])

    _backtrack_shared(0)

    if best_shared_bins is None or best_local_states is None:
        cross_desc = [
            {
                "group_id": g["group_id"],
                "classes": {k: len(v) for k, v in g["by_class"].items()},
            }
            for g in shared_groups
        ]
        raise GroupSplitInfeasibleError(
            f"KÜRESEL ÇEKİM SERİSİ AYRIMI NEDENİYLE HEDEF SAĞLANAMADI "
            f"(group_mode='{group_mode}', sınıflar_arası_ortak_seri={len(shared_groups)}): "
            f"Ortak seriler ({cross_desc[:5]}) parçalanmadan tüm 12 sınıfta "
            f"dev_cal>={target_per_split}, dev_val>={target_per_split}, "
            f"test_reserve>={target_per_split} koşulu sağlanamadı. Kural gevşetilmedi; duruldu."
        )

    split_names = ("dev_cal", "dev_val", "test_reserve")
    partitioned_by_class: dict[str, dict[str, list[dict[str, Any]]]] = {
        c: {"dev_cal": [], "dev_val": [], "test_reserve": []} for c in approved_classes
    }

    # 1) Sınıflar arası ortak grupları tek bir bölüme kilitleyerek ata
    for sg, b_idx in zip(shared_groups, best_shared_bins):
        sp_name = split_names[b_idx]
        for c, members in sg["by_class"].items():
            for m in members:
                m["target_split"] = sp_name
                partitioned_by_class[c][sp_name].append(m)

    # 2) Her sınıfın kendi yerel gruplarını DP geri-izleme ile ata
    for cls_name in approved_classes:
        info = local_dp_by_class[cls_name]
        ordered_local = info["ordered_local"]
        dp_layers = info["dp_layers"]
        cur_state = best_local_states[cls_name]
        local_bins = [0] * len(ordered_local)
        for step_idx in range(len(ordered_local) - 1, -1, -1):
            prev_state, chosen_bin = dp_layers[step_idx][cur_state]
            local_bins[step_idx] = chosen_bin
            cur_state = prev_state
        for lg, b_idx in zip(ordered_local, local_bins):
            sp_name = split_names[b_idx]
            for m in lg["by_class"][cls_name]:
                m["target_split"] = sp_name
                partitioned_by_class[cls_name][sp_name].append(m)

    # 3) Her sınıf ve bölüm içinde deterministik inceleme önceliği sıralaması
    for cls_name in approved_classes:
        for sp_name in split_names:
            partitioned_by_class[cls_name][sp_name].sort(
                key=lambda c: (
                    sum(
                        1
                        for fl in c["attention_flags_list"]
                        if not fl.startswith("dusuk_food_score:")
                    ),
                    -round(c["food_score"], 4),
                    hashlib.sha256(
                        f"{seed}:{cls_name}:{sp_name}:{c['meta']['filename']}".encode("utf-8")
                    ).hexdigest(),
                )
            )

    # 4) 12 sınıfın TAMAMININ birleşiminde küresel çekim serisi ayrıklığını doğrula
    global_cal_groups = {
        c["group_id"]
        for cls_name in approved_classes
        for c in partitioned_by_class[cls_name]["dev_cal"]
    }
    global_val_groups = {
        c["group_id"]
        for cls_name in approved_classes
        for c in partitioned_by_class[cls_name]["dev_val"]
    }
    global_tst_groups = {
        c["group_id"]
        for cls_name in approved_classes
        for c in partitioned_by_class[cls_name]["test_reserve"]
    }
    if (
        (global_cal_groups & global_val_groups)
        or (global_cal_groups & global_tst_groups)
        or (global_val_groups & global_tst_groups)
    ):
        raise AssertionError("Küresel (12 sınıf arası) çekim serisi sızıntısı tespit edildi!")

    # Fotoğrafçı yanlılığı (aynı fotoğrafçının farklı çekim serilerinin farklı bölümlerde yer alması) özeti
    creators_by_split: dict[str, set[str]] = {
        sp: {
            c["normalized_creator"]
            for cls_name in approved_classes
            for c in partitioned_by_class[cls_name][sp]
        }
        for sp in split_names
    }
    multi_split_creators = sorted(
        (creators_by_split["dev_cal"] & creators_by_split["dev_val"])
        | (creators_by_split["dev_cal"] & creators_by_split["test_reserve"])
        | (creators_by_split["dev_val"] & creators_by_split["test_reserve"])
    )

    partition_meta = {
        "group_mode": group_mode,
        "total_global_series_groups": len(global_groups),
        "cross_class_shared_series_count": len(shared_groups),
        "cross_class_shared_series_details": [
            {
                "group_id": sg["group_id"],
                "creator": sg["creator"],
                "assigned_split": split_names[b_idx],
                "class_member_counts": {
                    k: len(v) for k, v in sorted(sg["by_class"].items())
                },
            }
            for sg, b_idx in zip(shared_groups, best_shared_bins)
        ],
        "multi_split_distinct_series_creators_count": len(multi_split_creators),
        "multi_split_distinct_series_creators": multi_split_creators,
    }
    return partitioned_by_class, partition_meta


# ── Arşiv Akış Denetimi, Tekrar Eleme ve Karar Dosyası Doğrulayıcısı ──────────


def audit_and_deduplicate_archive_in_memory(
    archive_path: Path,
    *,
    expected_archive_sha256: str | None = EXPECTED_REAL_ARCHIVE_SHA256,
    approved_classes: list[str] = APPROVED_12_CLASSES,
    known_sha_override: set[str] | None = None,
    perceptual_refs_override: list[dict[str, str]] | None = None,
    retain_bytes_for_members: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, bytes], dict[str, Any]]:
    """
    LezizNet `.tar.gz` arşivini `extractall` kullanmadan `r|gz` akış modunda okur;
    tüm güvenlik, metadata, gerçek backend görsel doğrulama, çözünürlük ve
    SHA-256 + pHash/dHash tekilleştirme adımlarını tamamen bellekte yürütür.
    """
    archive_sha = verify_archive_sha256(archive_path, expected_archive_sha256)
    project_shas, project_perceptual_refs, hash_pool_counts = load_accessible_project_hashes(
        known_sha_override=known_sha_override,
        perceptual_refs_override=perceptual_refs_override,
    )

    approved_set = set(approved_classes)
    seen_tar_paths: set[str] = set()
    total_uncompressed = 0
    total_members = 0
    metadata_rows: list[dict[str, str]] | None = None

    raw_candidates_by_tar_path: dict[str, dict[str, Any]] = {}
    retained_raw_jpegs: dict[str, bytes] = {}
    raw_counts_by_class: Counter[str] = Counter()
    rejections_by_class: dict[str, Counter[str]] = {c: Counter() for c in approved_classes}
    explicit_exclusions_log: list[dict[str, str]] = []

    with tarfile.open(archive_path, mode="r|gz") as tf:
        for member in tf:
            norm_path = validate_tar_member_safety(member)
            total_members += 1
            if member.isdir():
                continue

            low_norm = norm_path.lower()
            if low_norm in seen_tar_paths:
                raise TarSecurityError(f"duplicate_tar_member:{norm_path}")
            seen_tar_paths.add(low_norm)

            total_uncompressed += member.size
            if total_uncompressed > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise TarSecurityError(
                    f"archive_total_uncompressed_exceeded:{total_uncompressed}"
                )

            if norm_path == "LezizNet/metadata.tsv":
                # Python 3.13 uyumluluğu: TextIOWrapper KULLANMADAN extractfile(...).read() + io.StringIO
                raw_tsv_bytes = read_tar_member_bytes_bounded(tf, member)
                tsv_text = raw_tsv_bytes.decode("utf-8-sig")
                reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
                if reader.fieldnames is None:
                    raise ArchiveIntegrityError("metadata.tsv başlık satırı boş!")
                metadata_rows = list(reader)

                for row_idx, r in enumerate(metadata_rows):
                    conf = (r.get("label_confidence") or "").strip()
                    food_lbl = (r.get("food_name") or "").strip()
                    if conf != "high" or "," in food_lbl or food_lbl not in approved_set:
                        continue

                    raw_counts_by_class[food_lbl] += 1
                    fname = (r.get("filename") or "").strip()
                    explicit_excl = detect_explicit_exclusion_reason(food_lbl, fname, r)
                    if explicit_excl is not None:
                        rej_bucket, explicit_reason = explicit_excl
                        rejections_by_class[food_lbl][rej_bucket] += 1
                        explicit_exclusions_log.append(
                            {
                                "food_name": food_lbl,
                                "filename": fname,
                                "title": (r.get("title") or "").strip(),
                                "category": rej_bucket,
                                "reason": explicit_reason,
                            }
                        )
                        continue

                    missing_cols = [
                        col for col in REQUIRED_METADATA_FIELDS if not (r.get(col) or "").strip()
                    ]
                    src_url = (r.get("source_url") or "").strip()
                    lic_url = (r.get("license_url") or "").strip()
                    if src_url and not HTTP_URL_RE.match(src_url):
                        missing_cols.append("invalid_source_url")
                    if lic_url and not HTTP_URL_RE.match(lic_url):
                        missing_cols.append("invalid_license_url")

                    fs_raw = (r.get("food_score") or "").strip()
                    try:
                        fs_val = float(fs_raw)
                        if not (0.0 <= fs_val <= 1.0):
                            missing_cols.append("out_of_range_food_score")
                    except ValueError:
                        fs_val = -1.0
                        missing_cols.append("invalid_food_score")

                    if missing_cols:
                        rejections_by_class[food_lbl]["missing_or_invalid_metadata"] += 1
                        continue

                    rel_fp = (r.get("filepath") or "").strip()
                    if "\\" in rel_fp or ".." in rel_fp.split("/") or rel_fp.startswith("/"):
                        raise TarSecurityError(f"unsafe_metadata_filepath:{rel_fp!r}")
                    tar_member_path = posixpath.normpath(f"LezizNet/{rel_fp}")
                    if tar_member_path in raw_candidates_by_tar_path:
                        rejections_by_class[food_lbl]["duplicate_metadata_filepath"] += 1
                        continue

                    raw_candidates_by_tar_path[tar_member_path] = {
                        "row_idx": row_idx,
                        "tar_path": tar_member_path,
                        "meta": dict(r),
                        "food_name": food_lbl,
                        "food_score": fs_val,
                        "normalized_creator": normalize_creator_identity(r.get("creator", "")),
                        "image_info": None,
                    }

            elif norm_path in raw_candidates_by_tar_path:
                cand = raw_candidates_by_tar_path[norm_path]
                cls_lbl = cand["food_name"]
                raw_img_bytes = read_tar_member_bytes_bounded(tf, member)
                ext = posixpath.splitext(norm_path)[1]
                try:
                    img_info = validate_leziznet_image_in_memory(raw_img_bytes, ext)
                    cand["image_info"] = img_info
                    if retain_bytes_for_members is None or norm_path in retain_bytes_for_members:
                        retained_raw_jpegs[norm_path] = raw_img_bytes
                except ValueError as v_err:
                    reason_key = str(v_err).split(":", 1)[0][:45]
                    rejections_by_class[cls_lbl][reason_key] += 1

    if metadata_rows is None:
        raise ArchiveIntegrityError("Arşiv içinde 'LezizNet/metadata.tsv' bulunamadı!")

    # Arşivde eksik görsel dosyası kontrolü
    valid_decoded: list[dict[str, Any]] = []
    for cand in sorted(raw_candidates_by_tar_path.values(), key=lambda x: x["row_idx"]):
        if cand["image_info"] is None:
            # Eğer yukarıda görüntü hatasıyla sayılmadıysa arşivde üye eksiktir
            # (ancak zaten sayıldıysa çift saymamak için bayrak kontrolü)
            continue
        valid_decoded.append(cand)

    for tar_p, cand in raw_candidates_by_tar_path.items():
        if tar_p.lower() not in seen_tar_paths:
            rejections_by_class[cand["food_name"]]["missing_image_in_archive"] += 1

    # Kesin tekrar (mevcut proje veri kümeleri + tüm 12 sınıf içi/arası SHA-256, source_id, source_url)
    used_shas = set(project_shas)
    used_source_ids: set[str] = set()
    used_source_urls: set[str] = set()

    # Yüksek çözünürlüklü ve yüksek food_score'lu temsilciyi korumak için kalite sırasına diz
    quality_sorted = sorted(
        valid_decoded,
        key=lambda c: (
            -int(c["image_info"]["short_edge"]),
            -round(c["food_score"], 4),
            c["meta"]["filename"],
        ),
    )

    kept_unique: list[dict[str, Any]] = []
    for cand in quality_sorted:
        cls_lbl = cand["food_name"]
        inf = cand["image_info"]
        m = cand["meta"]
        cand_shas = {inf["original_sha256"].lower(), inf["compat_rgb_sha256"].lower()}
        sid = m["source_id"].strip()
        surl = m["source_url"].strip()

        if (cand_shas & used_shas) or (sid in used_source_ids) or (surl in used_source_urls):
            rejections_by_class[cls_lbl]["exact_duplicate_sha_or_source"] += 1
            retained_raw_jpegs.pop(cand["tar_path"], None)
            continue

        # Harici proje pHash/dHash yakın-tekrar kontrolü
        ext_near = any(
            hamming_distance_hex64(inf["phash_64"], ref["phash_64"]) <= PHASH_SUSPICIOUS_THRESHOLD
            or hamming_distance_hex64(inf["dhash_64"], ref["dhash_64"]) <= DHASH_SUSPICIOUS_THRESHOLD
            for ref in project_perceptual_refs
        )
        if ext_near:
            rejections_by_class[cls_lbl]["near_duplicate_against_existing_datasets"] += 1
            retained_raw_jpegs.pop(cand["tar_path"], None)
            continue

        # Sınıflar içi ve sınıflar arası pHash/dHash yakın-tekrar kontrolü
        int_near = any(
            hamming_distance_hex64(inf["phash_64"], k["image_info"]["phash_64"])
            <= PHASH_SUSPICIOUS_THRESHOLD
            or hamming_distance_hex64(inf["dhash_64"], k["image_info"]["dhash_64"])
            <= DHASH_SUSPICIOUS_THRESHOLD
            for k in kept_unique
        )
        if int_near:
            rejections_by_class[cls_lbl]["near_duplicate_within_leziznet"] += 1
            retained_raw_jpegs.pop(cand["tar_path"], None)
            continue

        flags = compute_attention_flags(m, cand["food_score"])
        cand["attention_flags_list"] = flags
        cand["attention_flags"] = "; ".join(flags)

        used_shas.update(cand_shas)
        used_source_ids.add(sid)
        used_source_urls.add(surl)
        kept_unique.append(cand)

    by_class: dict[str, list[dict[str, Any]]] = {c: [] for c in approved_classes}
    for cand in kept_unique:
        by_class[cand["food_name"]].append(cand)

    audit_meta = {
        "archive_path": str(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_sha256": archive_sha,
        "total_tar_members_verified": total_members,
        "total_uncompressed_bytes": total_uncompressed,
        "metadata_total_rows": len(metadata_rows),
        "existing_project_hash_pool_counts": hash_pool_counts,
        "raw_counts_by_class": {c: int(raw_counts_by_class[c]) for c in approved_classes},
        "raw_total_12_classes": int(sum(raw_counts_by_class[c] for c in approved_classes)),
        "explicit_exclusions": explicit_exclusions_log,
        "rejections_by_class": {c: dict(sorted(cnt.items())) for c, cnt in rejections_by_class.items()},
        "eligible_counts_by_class": {c: len(by_class[c]) for c in approved_classes},
        "eligible_total_12_classes": int(sum(len(by_class[c]) for c in approved_classes)),
    }
    return by_class, retained_raw_jpegs, audit_meta


def extract_specific_members_from_tar(
    archive_path: Path,
    member_to_expected_sha: dict[str, str],
    *,
    expected_archive_sha256: str | None = EXPECTED_REAL_ARCHIVE_SHA256,
) -> dict[str, bytes]:
    """Yalnızca ihtiyaç duyulan belirli yedek görselleri arşivden belleğe güvenli okur."""
    if not member_to_expected_sha:
        return {}
    verify_archive_sha256(archive_path, expected_archive_sha256)
    found: dict[str, bytes] = {}
    with tarfile.open(archive_path, mode="r|gz") as tf:
        for member in tf:
            norm = validate_tar_member_safety(member)
            if member.isfile() and norm in member_to_expected_sha:
                raw = read_tar_member_bytes_bounded(tf, member)
                actual_sha = hashlib.sha256(raw).hexdigest()
                if actual_sha != member_to_expected_sha[norm]:
                    raise ArchiveIntegrityError(
                        f"Yedek üye SHA-256 uyuşmazlığı ({norm}): "
                        f"beklenen={member_to_expected_sha[norm]}, alınan={actual_sha}"
                    )
                found[norm] = raw
    missing = set(member_to_expected_sha.keys()) - set(found.keys())
    if missing:
        raise FileNotFoundError(f"Arşivde beklenen yedek üyeler bulunamadı: {sorted(missing)}")
    return found


def parse_and_validate_leziznet_decisions(decisions_path: Path) -> list[dict[str, str]]:
    """
    UTF-8 BOM (`utf-8-sig`) içeren ve içermeyen CSV veya JSON inceleme karar dosyalarını
    salt okunur doğrular; tek bir satır bile geçersizse tüm aktarımı reddeder.
    """
    if not decisions_path.is_file():
        raise FileNotFoundError(f"Karar dosyası bulunamadı: {decisions_path}")

    # utf-8-sig hem UTF-8 BOM'lu hem BOM'suz dosyaları güvenle okur
    raw_text = decisions_path.read_text(encoding="utf-8-sig")
    suffix = decisions_path.suffix.lower()
    raw_items: list[dict[str, Any]] = []

    if suffix == ".json":
        try:
            parsed = json.loads(raw_text)
        except Exception as exc:
            raise DecisionValidationError(f"invalid_json:{exc}") from exc
        if isinstance(parsed, dict):
            if not isinstance(parsed.get("decisions"), list):
                raise DecisionValidationError("json_missing_decisions_list")
            raw_items = parsed["decisions"]
        elif isinstance(parsed, list):
            raw_items = parsed
        else:
            raise DecisionValidationError("json_root_must_be_object_or_list")
        for idx, item in enumerate(raw_items, start=1):
            if not isinstance(item, dict):
                raise DecisionValidationError(f"row_{idx}_not_object")
            missing = [k for k in LEZIZNET_DECISION_REQUIRED_COLUMNS if k not in item]
            if missing:
                raise DecisionValidationError(f"row_{idx}_missing_columns:{missing}")
    elif suffix == ".csv":
        reader = csv.DictReader(io.StringIO(raw_text))
        if reader.fieldnames is None:
            raise DecisionValidationError("empty_csv_header")
        missing = [c for c in LEZIZNET_DECISION_REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise DecisionValidationError(f"missing_csv_columns:{missing}")
        for idx, row in enumerate(reader, start=1):
            if None in row or any(
                row.get(k) is None for k in LEZIZNET_DECISION_REQUIRED_COLUMNS
            ):
                raise DecisionValidationError(f"row_{idx}_malformed_column_count")
            raw_items.append(row)
    else:
        raise DecisionValidationError(f"unsupported_decision_extension:{suffix}")

    if not raw_items:
        raise DecisionValidationError("empty_decisions_file")

    validated: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()

    for idx, item in enumerate(raw_items, start=1):
        rec_id = str(item.get("record_id") or "").strip()
        food_name = str(item.get("food_name") or "").strip()
        target_split = str(item.get("target_split") or "").strip()
        status = str(item.get("review_status") or "").strip()
        reason = str(item.get("review_reason") or "").strip()
        note = str(item.get("reviewer_note") or "").strip()
        sha = str(item.get("rgb_sha256") or "").strip().lower()
        updated_at = str(item.get("updated_at") or "").strip()

        if not rec_id:
            raise DecisionValidationError(f"row_{idx}_empty_record_id")
        if rec_id in seen_ids:
            raise DecisionValidationError(f"duplicate_record_id:{rec_id}")
        seen_ids.add(rec_id)

        if not SHA256_HEX_RE.match(sha):
            raise DecisionValidationError(f"row_{idx}_invalid_sha256:{rec_id}")
        if sha in seen_shas:
            raise DecisionValidationError(f"duplicate_rgb_sha256:{sha}")
        seen_shas.add(sha)

        if target_split == "test_reserve" or target_split not in ("dev_cal", "dev_val"):
            raise DecisionValidationError(
                f"row_{idx}_invalid_or_locked_target_split:{rec_id}:{target_split!r}"
            )
        if status not in VALID_REVIEW_STATUSES:
            raise DecisionValidationError(f"row_{idx}_invalid_review_status:{rec_id}:{status!r}")
        if updated_at:
            parse_iso8601_utc(updated_at)

        validated.append(
            {
                "record_id": rec_id,
                "food_name": food_name,
                "target_split": target_split,
                "review_status": status,
                "review_reason": reason,
                "reviewer_note": note,
                "rgb_sha256": sha,
                "updated_at": updated_at,
            }
        )

    return validated


def apply_leziznet_decisions_to_rows(
    staging_rows: list[dict[str, str]],
    decisions: list[dict[str, str]],
    *,
    allow_override: bool = False,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """
    Tüm karar kayıtlarını staging satırlarına karşı (`record_id + rgb_sha256 + food_name + target_split`)
    atomik olarak doğrular. Eski/farklı bir karar mevcut kesinleşmiş bir kararı ezmeye çalışırsa
    `allow_override=True` verilmedikçe `DecisionConflictError` fırlatır.
    """
    by_id = {r["record_id"]: idx for idx, r in enumerate(staging_rows)}
    updated = [dict(r) for r in staging_rows]
    applied_count = 0
    idempotent_count = 0

    for d in decisions:
        rec_id = d["record_id"]
        if rec_id not in by_id:
            raise DecisionValidationError(f"unknown_record_id:{rec_id}")
        row = updated[by_id[rec_id]]
        if row["rgb_sha256"].lower() != d["rgb_sha256"]:
            raise DecisionValidationError(f"sha256_mismatch_for_record:{rec_id}")
        if row["food_name"] != d["food_name"] or row["target_split"] != d["target_split"]:
            raise DecisionValidationError(
                f"class_or_split_mismatch:{rec_id}:expected={row['food_name']}/{row['target_split']}"
            )

        curr_st = row["review_status"]
        new_st = d["review_status"]
        same_payload = (
            curr_st == new_st
            and row.get("review_reason", "") == d["review_reason"]
            and row.get("reviewer_note", "") == d["reviewer_note"]
        )
        if same_payload:
            idempotent_count += 1
            continue

        if curr_st != "pending_review" and not allow_override:
            raise DecisionConflictError(
                f"Karar çelişkisi ({rec_id}): mevcut='{curr_st}' -> yeni='{new_st}'. "
                "Önceki kararların sessizce ezilmesi engellendi (--allow-decision-override gerekli)."
            )

        if curr_st != "pending_review" and allow_override:
            curr_ts = row.get("reviewed_at_utc", "")
            new_ts = d["updated_at"]
            if curr_ts and new_ts and parse_iso8601_utc(new_ts) < parse_iso8601_utc(curr_ts):
                raise DecisionConflictError(
                    f"Daha eski zaman damgalı karar ({rec_id}: {new_ts} < {curr_ts}) reddedildi."
                )

        row["review_status"] = new_st
        row["review_reason"] = d["review_reason"]
        row["reviewer_note"] = d["reviewer_note"]
        row["reviewed_at_utc"] = d["updated_at"]
        applied_count += 1

    return updated, {
        "total_decision_rows": len(decisions),
        "newly_applied_or_changed": applied_count,
        "unchanged_idempotent": idempotent_count,
    }


# ── Ana İş Akışı Fonksiyonları (`prepare`, `sync-review`, `finalize`, `verify-only`) ──


def _candidate_to_serializable_entry(
    cand: dict[str, Any],
    *,
    group_mode: str,
) -> dict[str, Any]:
    m = cand["meta"]
    inf = cand["image_info"]
    return {
        "food_name": cand["food_name"],
        "class_slug": slugify_class_name(cand["food_name"]),
        "target_split": cand["target_split"],
        "group_mode": group_mode,
        "group_id": cand["group_id"],
        "archive_member_path": cand["tar_path"],
        "original_filename": m["filename"].strip(),
        "source": m["source"].strip(),
        "origin_scrape": (m.get("origin_scrape") or "").strip(),
        "source_id": m["source_id"].strip(),
        "creator": m["creator"].strip(),
        "normalized_creator": cand["normalized_creator"],
        "source_url": m["source_url"].strip(),
        "license": m["license"].strip(),
        "license_url": m["license_url"].strip(),
        "title": (m.get("title") or "").strip(),
        "food_name_source": (m.get("food_name_source") or "").strip(),
        "food_score": f"{cand['food_score']:.4f}",
        "attention_flags": cand["attention_flags"],
        "width": str(inf["width"]),
        "height": str(inf["height"]),
        "original_sha256": inf["original_sha256"],
        "compat_rgb_sha256": inf["compat_rgb_sha256"],
        "phash_64": inf["phash_64"],
        "dhash_64": inf["dhash_64"],
    }


def _make_dev_staging_row(entry: dict[str, Any], rec_id: str, rel_img_path: str) -> dict[str, str]:
    return {
        "record_id": rec_id,
        "food_name": entry["food_name"],
        "class_slug": entry["class_slug"],
        "target_split": entry["target_split"],
        "calibration_split": "",
        "split_type": "OOD",
        "ood_type": "near_ood_turkish",
        "group_mode": entry["group_mode"],
        "group_id": entry["group_id"],
        "source_dataset": "leziznet",
        "archive_member_path": entry["archive_member_path"],
        "original_filename": entry["original_filename"],
        "source": entry["source"],
        "origin_scrape": entry["origin_scrape"],
        "source_id": entry["source_id"],
        "creator": entry["creator"],
        "normalized_creator": entry["normalized_creator"],
        "source_url": entry["source_url"],
        "license": entry["license"],
        "license_url": entry["license_url"],
        "title": entry["title"],
        "food_name_source": entry["food_name_source"],
        "food_score": entry["food_score"],
        "attention_flags": entry["attention_flags"],
        "width": entry["width"],
        "height": entry["height"],
        "image_path": rel_img_path,
        "original_sha256": entry["original_sha256"],
        "rgb_sha256": entry["original_sha256"],
        "compat_rgb_sha256": entry["compat_rgb_sha256"],
        "phash_64": entry["phash_64"],
        "dhash_64": entry["dhash_64"],
        "review_status": "pending_review",
        "review_reason": "",
        "reviewer_note": "",
        "reviewed_at_utc": "",
    }


def prepare_leziznet_staging(
    *,
    archive_path: Path = DEFAULT_LEZIZNET_ARCHIVE_PATH,
    expected_archive_sha256: str | None = EXPECTED_REAL_ARCHIVE_SHA256,
    approved_classes: list[str] = APPROVED_12_CLASSES,
    stage_classes: list[str] | None = None,
    target_per_split: int = TARGET_PER_SPLIT,
    group_mode: str = "creator_series",
    seed: int = SEED,
    data_dir: Path = DATA_DIR,
    dev_staging_csv: Path = LEZIZNET_DEV_STAGING_CSV,
    reserve_state_json: Path = LEZIZNET_RESERVE_STATE_JSON,
    test_pool_csv: Path = LEZIZNET_TEST_POOL_CSV,
    report_json: Path = LEZIZNET_REPORT_JSON,
    collages_dir: Path = DEFAULT_COLLAGES_DIR,
    review_html: Path = DEFAULT_REVIEW_HTML,
    workspace_budget_limit: int = MAX_WORKSPACE_OOD_NONFOOD_BYTES,
    known_sha_override: set[str] | None = None,
    perceptual_refs_override: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """
    1) İlk çalıştırmada arşivi bellekte denetler, 12 sınıfın tamamında grup bazlı 3'lü ayrımı
       çözer (`dev_cal`, `dev_val`, `test_reserve`), bağımsız test havuzunu kilitleyerek ayırır
       (test görsellerini diske ÇIKARMAZ) ve istenen geliştirme sınıflarının yalnızca aktif
       (`5 + 5 = 10`) geliştirme adaylarını çıkarıp kolaj + HTML üretir.
    2) Önceden kısmi sınıf (`--stage-classes poğaça,kokoreç`) hazırlanmışsa mevcut inceleme
       kararlarını koruyarak yalnızca henüz çıkarılmamış eksik sınıfları ekler.
    """
    if group_mode != APPROVED_GROUP_MODE:
        raise ValueError(
            f"Yalnızca onaylanan '{APPROVED_GROUP_MODE}' grup ayrımı desteklenmektedir "
            f"(verilen: {group_mode!r}); 'creator_strict' kullanılmaz."
        )
    classes_requested = list(stage_classes) if stage_classes else list(approved_classes)
    unknown_req = set(classes_requested) - set(approved_classes)
    if unknown_req:
        raise ValueError(f"Onaylanmamış sınıf(lar) istendi: {sorted(unknown_req)}")

    extra_tracked = [
        data_dir / "leziznet_ood",
        dev_staging_csv,
        reserve_state_json,
        test_pool_csv,
        report_json,
        collages_dir,
        review_html,
    ]
    base_budget_usage = enforce_workspace_disk_budget(
        0,
        workspace_budget_limit=workspace_budget_limit,
        extra_workspace_paths=extra_tracked,
    )
    running_workspace_bytes = int(base_budget_usage["workspace_ood_and_nonfood_total_bytes"])

    newly_created_files: list[Path] = []
    base_sync_usage = enforce_workspace_disk_budget(
        0,
        workspace_budget_limit=workspace_budget_limit,
        extra_workspace_paths=extra_tracked,
    )
    running_sync_bytes = int(base_sync_usage["workspace_ood_and_nonfood_total_bytes"])
    backup_files: dict[Path, bytes | None] = {}
    for tracked_meta in (dev_staging_csv, reserve_state_json, test_pool_csv, report_json, review_html):
        backup_files[tracked_meta] = tracked_meta.read_bytes() if tracked_meta.is_file() else None
    preexisting_collages = set(collages_dir.glob("*.jpg")) if collages_dir.is_dir() else set()

    try:
        if reserve_state_json.is_file() and dev_staging_csv.is_file():
            # Mevcut ayrım planı ve kararları koruyarak yalnızca eksik sınıfları tamamla
            state = json.loads(reserve_state_json.read_text(encoding="utf-8"))
            if state.get("group_mode") != group_mode:
                raise ValueError(
                    f"Mevcut state group_mode={state.get('group_mode')!r} ile istenen "
                    f"{group_mode!r} çelişiyor!"
                )
            with open(dev_staging_csv, mode="r", encoding="utf-8-sig", newline="") as f:
                working_dev_rows = [dict(r) for r in csv.DictReader(f)]
            already_staged_classes = {r["food_name"] for r in working_dev_rows}
            classes_to_extract_now = [
                c for c in classes_requested if c not in already_staged_classes
            ]

            needed_members: dict[str, str] = {}
            pending_initial_by_class = state.get("unstaged_initial_dev_by_class", {})
            for cls_name in classes_to_extract_now:
                for entry in pending_initial_by_class.get(cls_name, []):
                    needed_members[entry["archive_member_path"]] = entry["original_sha256"]

            raw_jpegs = extract_specific_members_from_tar(
                archive_path,
                needed_members,
                expected_archive_sha256=expected_archive_sha256,
            )
            audit_meta = state["audit_meta"]
        else:
            # Tam bellek içi denetim ve 12 sınıf grup ayrımı
            by_class, all_raw_jpegs, audit_meta = audit_and_deduplicate_archive_in_memory(
                archive_path,
                expected_archive_sha256=expected_archive_sha256,
                approved_classes=approved_classes,
                known_sha_override=known_sha_override,
                perceptual_refs_override=perceptual_refs_override,
            )

            # 12 sınıfın TAMAMINDA küresel çekim serisi bazlı ayrımı zorunlu doğrula
            partitioned_by_class, partition_meta = partition_global_groups_3way(
                by_class,
                approved_classes=approved_classes,
                target_per_split=target_per_split,
                group_mode=group_mode,
                seed=seed,
            )
            audit_meta["global_group_partition"] = partition_meta

            # Bağımsız test havuzu manifesti (hiçbir test JPEG'i diske çıkarılmaz; unreviewed kilitlenir)
            test_rows: list[dict[str, str]] = []
            dev_reserves_state: dict[str, dict[str, list[dict[str, Any]]]] = {}
            unstaged_initial_dev_by_class: dict[str, list[dict[str, Any]]] = {}

            for cls_name in approved_classes:
                slug = slugify_class_name(cls_name)
                pools = partitioned_by_class[cls_name]

                for t_idx, cand in enumerate(pools["test_reserve"], start=1):
                    entry = _candidate_to_serializable_entry(cand, group_mode=group_mode)
                    role = (
                        "primary_test_candidate"
                        if t_idx <= target_per_split
                        else "reserve_test_candidate"
                    )
                    test_rows.append(
                        {
                            "record_id": f"lzn_test_{slug}_{t_idx:03d}",
                            "pool_role": role,
                            **entry,
                            "split_type": "OOD",
                            "ood_type": "near_ood_turkish",
                            "source_dataset": "leziznet",
                            "review_status": "locked_unreviewed_phase5",
                            "phase5_verification_note": (
                                "Kilitli Aşama 5 bağımsız test adayı; kalibrasyon galerisine dahil "
                                "edilmemiştir ve model tahminleri görülmeden Aşama 5'te doğrulanacaktır."
                            ),
                        }
                    )

                cal_entries = [
                    _candidate_to_serializable_entry(c, group_mode=group_mode)
                    for c in pools["dev_cal"]
                ]
                val_entries = [
                    _candidate_to_serializable_entry(c, group_mode=group_mode)
                    for c in pools["dev_val"]
                ]
                unstaged_initial_dev_by_class[cls_name] = (
                    cal_entries[:target_per_split] + val_entries[:target_per_split]
                )
                dev_reserves_state[cls_name] = {
                    "dev_cal": cal_entries[target_per_split:],
                    "dev_val": val_entries[target_per_split:],
                }

            state = {
                "schema_version": "4A.3-v1",
                "seed": seed,
                "group_mode": group_mode,
                "target_per_split": target_per_split,
                "approved_classes": approved_classes,
                "archive_path": str(archive_path),
                "expected_archive_sha256": expected_archive_sha256,
                "audit_meta": audit_meta,
                "dev_reserves_by_class": dev_reserves_state,
                "unstaged_initial_dev_by_class": unstaged_initial_dev_by_class,
                "next_seq_by_class": {c: 1 for c in approved_classes},
            }
            working_dev_rows = []
            classes_to_extract_now = list(classes_requested)
            raw_jpegs = all_raw_jpegs
            save_csv_atomic(test_rows, TEST_RESERVE_CSV_COLUMNS, test_pool_csv)

        # Yalnızca istenen yeni geliştirme sınıflarının aktif (5+5) görsellerini diske yaz
        newly_extracted_count = 0
        for cls_name in order_classes_by_priority(
            classes_to_extract_now,
            reserve_counts_by_class={
                c: len(state["dev_reserves_by_class"][c]["dev_cal"])
                + len(state["dev_reserves_by_class"][c]["dev_val"])
                for c in state["approved_classes"]
            },
        ):
            slug = slugify_class_name(cls_name)
            entries_to_stage = state["unstaged_initial_dev_by_class"].pop(cls_name, [])
            for entry in entries_to_stage:
                seq = int(state["next_seq_by_class"][cls_name])
                state["next_seq_by_class"][cls_name] = seq + 1
                rec_id = f"lzn_{slug}_{seq:03d}"
                rel_img = f"leziznet_ood/dev/{slug}/{rec_id}.jpg"
                abs_img = data_dir / rel_img
                abs_img.parent.mkdir(parents=True, exist_ok=True)

                img_bytes = raw_jpegs[entry["archive_member_path"]]
                projected = running_workspace_bytes + len(img_bytes) + 8192
                if projected > workspace_budget_limit:
                    raise RuntimeError(
                        f"Çalışma dizini OOD/non-food disk bütçesi aşıldı: "
                        f"tahmini={projected:,} bayt, sınır={workspace_budget_limit:,} bayt."
                    )
                with open(abs_img, mode="xb") as out_f:
                    out_f.write(img_bytes)
                running_workspace_bytes += len(img_bytes)
                newly_created_files.append(abs_img)
                if file_sha256(abs_img) != entry["original_sha256"]:
                    raise RuntimeError(f"Geri-okuma SHA-256 hatası: {abs_img}")

                working_dev_rows.append(_make_dev_staging_row(entry, rec_id, rel_img))
                newly_extracted_count += 1

        reserve_totals_by_class = {
            c: len(state["dev_reserves_by_class"][c]["dev_cal"])
            + len(state["dev_reserves_by_class"][c]["dev_val"])
            for c in state["approved_classes"]
        }
        prio_order = order_classes_by_priority(
            state["approved_classes"], reserve_counts_by_class=reserve_totals_by_class
        )
        prio_rank = {c: i for i, c in enumerate(prio_order)}
        working_dev_rows.sort(
            key=lambda r: (
                prio_rank.get(r["food_name"], 999),
                0 if r["target_split"] == "dev_cal" else 1,
                r["record_id"],
            )
        )

        save_csv_atomic(working_dev_rows, DEV_STAGING_CSV_COLUMNS, dev_staging_csv)
        atomic_write_bytes(
            reserve_state_json,
            (json.dumps(state, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )

        review_pack = generate_review_pack_from_staging(
            dev_staging_csv,
            data_dir=data_dir,
            collages_dir=collages_dir,
            output_html=review_html,
            reserve_counts_by_class=reserve_totals_by_class,
        )

        disk_stats = measure_combined_disk_usage(
            archive_path=archive_path,
            extra_workspace_paths=extra_tracked,
        )
        report_payload = {
            "stage": "4A.3_leziznet_turkish_ood_staging",
            "seed": seed,
            "group_mode": group_mode,
            "target_per_split": target_per_split,
            "priority_class_order": prio_order,
            "staged_dev_classes": sorted({r["food_name"] for r in working_dev_rows}),
            "unstaged_dev_classes": sorted(state["unstaged_initial_dev_by_class"].keys()),
            "newly_extracted_dev_images": newly_extracted_count,
            "total_staged_dev_images": len(working_dev_rows),
            "remaining_dev_reserves_by_class": {
                c: {
                    "dev_cal": len(state["dev_reserves_by_class"][c]["dev_cal"]),
                    "dev_val": len(state["dev_reserves_by_class"][c]["dev_val"]),
                    "total_dev_reserves": reserve_totals_by_class[c],
                }
                for c in prio_order
            },
            "test_reserve_isolation": {
                "locked_until_phase5": True,
                "test_images_extracted_to_disk": 0,
                "included_in_calibration_gallery_or_collages": False,
                "test_manifest_csv": str(test_pool_csv),
            },
            "review_pack": review_pack,
            "audit_summary": audit_meta,
            "disk_usage": disk_stats,
        }
        atomic_write_bytes(
            report_json,
            (json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        return report_payload

    except Exception:
        for fp in reversed(newly_created_files):
            try:
                fp.unlink(missing_ok=True)
            except OSError:
                pass
        if collages_dir.is_dir():
            for cp in collages_dir.glob("*.jpg"):
                if cp not in preexisting_collages:
                    cp.unlink(missing_ok=True)
        for meta_fp, orig_bytes in backup_files.items():
            if orig_bytes is None:
                meta_fp.unlink(missing_ok=True)
            else:
                atomic_write_bytes(meta_fp, orig_bytes)
        raise


def sync_review_and_replenish(
    *,
    decisions_csv: Path,
    allow_decision_override: bool = False,
    archive_path: Path | None = None,
    expected_archive_sha256: str | None = None,
    data_dir: Path = DATA_DIR,
    dev_staging_csv: Path = LEZIZNET_DEV_STAGING_CSV,
    reserve_state_json: Path = LEZIZNET_RESERVE_STATE_JSON,
    report_json: Path = LEZIZNET_REPORT_JSON,
    collages_dir: Path = DEFAULT_COLLAGES_DIR,
    review_html: Path = DEFAULT_REVIEW_HTML,
    workspace_budget_limit: int = MAX_WORKSPACE_OOD_NONFOOD_BYTES,
) -> dict[str, Any]:
    """
    İnceleme kararlarını (`UTF-8` ve `UTF-8 BOM` destekli) doğrular, önceki kararları korur
    ve YALNIZCA `approved + pending_review < target_per_split` durumuna düşen eksik sınıflar
    için aynı bölümün (`dev_cal` veya `dev_val`) grup-ayrık yedek kuyruğundan yeni aday çıkarır.
    """
    if not dev_staging_csv.is_file() or not reserve_state_json.is_file():
        raise FileNotFoundError("sync-review öncesinde prepare çalıştırılmış olmalıdır.")

    state = json.loads(reserve_state_json.read_text(encoding="utf-8"))
    with open(dev_staging_csv, mode="r", encoding="utf-8-sig", newline="") as f:
        orig_rows = [dict(r) for r in csv.DictReader(f)]

    parsed_decisions = parse_and_validate_leziznet_decisions(decisions_csv)
    updated_rows, decision_summary = apply_leziznet_decisions_to_rows(
        orig_rows,
        parsed_decisions,
        allow_override=allow_decision_override,
    )

    target_per_split = int(state["target_per_split"])
    reserves_by_class: dict[str, dict[str, list[dict[str, Any]]]] = json.loads(
        json.dumps(state["dev_reserves_by_class"])
    )
    next_seq: dict[str, int] = dict(state["next_seq_by_class"])

    staged_classes = sorted({r["food_name"] for r in updated_rows})
    entries_to_pull: list[tuple[str, str, dict[str, Any]]] = []

    for cls_name in staged_classes:
        for sp_name in ("dev_cal", "dev_val"):
            active_cnt = sum(
                1
                for r in updated_rows
                if r["food_name"] == cls_name
                and r["target_split"] == sp_name
                and r["review_status"] in ("approved", "pending_review")
            )
            deficit = max(0, target_per_split - active_cnt)
            if deficit == 0:
                continue
            avail_queue = reserves_by_class[cls_name][sp_name]
            if len(avail_queue) < deficit:
                raise InsufficientCandidatesError(
                    f"YEDEK ADAY YETERSİZ (sınıf='{cls_name}', bölüm='{sp_name}'): "
                    f"eksik={deficit}, kalan grup-ayrık yedek={len(avail_queue)}. "
                    "Bağımsız test_reserve havuzundan veya diğer bölümden aday aktarımına izin verilmez; "
                    "işlem hiçbir dosya değiştirilmeden durduruldu."
                )
            for _ in range(deficit):
                pulled = avail_queue.pop(0)
                entries_to_pull.append((cls_name, sp_name, pulled))

    eff_archive = archive_path or Path(state["archive_path"])
    eff_sha = (
        expected_archive_sha256
        if expected_archive_sha256 is not None
        else state.get("expected_archive_sha256")
    )

    member_sha_map = {
        e["archive_member_path"]: e["original_sha256"] for _, _, e in entries_to_pull
    }
    pulled_bytes = (
        extract_specific_members_from_tar(
            eff_archive, member_sha_map, expected_archive_sha256=eff_sha
        )
        if member_sha_map
        else {}
    )

    extra_tracked = [
        data_dir / "leziznet_ood",
        dev_staging_csv,
        reserve_state_json,
        report_json,
        collages_dir,
        review_html,
    ]
    newly_created_files: list[Path] = []
    base_sync_usage = enforce_workspace_disk_budget(
        0,
        workspace_budget_limit=workspace_budget_limit,
        extra_workspace_paths=extra_tracked,
    )
    running_sync_bytes = int(base_sync_usage["workspace_ood_and_nonfood_total_bytes"])
    backup_staging = dev_staging_csv.read_bytes()
    backup_state = reserve_state_json.read_bytes()
    backup_report = report_json.read_bytes() if report_json.is_file() else None
    backup_html = review_html.read_bytes() if review_html.is_file() else None

    try:
        replenished_classes: set[str] = set()
        for cls_name, _, entry in entries_to_pull:
            slug = slugify_class_name(cls_name)
            seq = int(next_seq[cls_name])
            next_seq[cls_name] = seq + 1
            rec_id = f"lzn_{slug}_{seq:03d}"
            rel_img = f"leziznet_ood/dev/{slug}/{rec_id}.jpg"
            abs_img = data_dir / rel_img
            abs_img.parent.mkdir(parents=True, exist_ok=True)

            raw_jpg = pulled_bytes[entry["archive_member_path"]]
            projected_sync = running_sync_bytes + len(raw_jpg) + 4096
            if projected_sync > workspace_budget_limit:
                raise RuntimeError(
                    f"Çalışma dizini OOD/non-food disk bütçesi aşıldı: "
                    f"tahmini={projected_sync:,} bayt, sınır={workspace_budget_limit:,} bayt."
                )
            with open(abs_img, mode="xb") as out_f:
                out_f.write(raw_jpg)
            running_sync_bytes += len(raw_jpg)
            newly_created_files.append(abs_img)
            if file_sha256(abs_img) != entry["original_sha256"]:
                raise RuntimeError(f"Yedek JPEG geri-okuma SHA-256 hatası: {abs_img}")

            updated_rows.append(_make_dev_staging_row(entry, rec_id, rel_img))
            replenished_classes.add(cls_name)

        state["dev_reserves_by_class"] = reserves_by_class
        state["next_seq_by_class"] = next_seq

        reserve_totals_by_class = {
            c: len(reserves_by_class[c]["dev_cal"]) + len(reserves_by_class[c]["dev_val"])
            for c in state["approved_classes"]
        }
        prio_order = order_classes_by_priority(
            state["approved_classes"], reserve_counts_by_class=reserve_totals_by_class
        )
        prio_rank = {c: i for i, c in enumerate(prio_order)}
        updated_rows.sort(
            key=lambda r: (
                prio_rank.get(r["food_name"], 999),
                0 if r["target_split"] == "dev_cal" else 1,
                r["record_id"],
            )
        )

        save_csv_atomic(updated_rows, DEV_STAGING_CSV_COLUMNS, dev_staging_csv)
        atomic_write_bytes(
            reserve_state_json,
            (json.dumps(state, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )

        touched_classes = {r["food_name"] for r in parsed_decisions} | replenished_classes
        review_pack = generate_review_pack_from_staging(
            dev_staging_csv,
            data_dir=data_dir,
            collages_dir=collages_dir,
            output_html=review_html,
            reserve_counts_by_class=reserve_totals_by_class,
            only_collage_classes=touched_classes if touched_classes else None,
        )

        summary = {
            "decision_summary": decision_summary,
            "newly_replenished_count": len(entries_to_pull),
            "replenished_classes": sorted(replenished_classes),
            "status_counts": dict(sorted(Counter(r["review_status"] for r in updated_rows).items())),
            "review_pack": review_pack,
        }
        if report_json.is_file():
            rep = json.loads(report_json.read_text(encoding="utf-8"))
            rep["last_sync_review"] = summary
            rep["disk_usage"] = measure_combined_disk_usage(
                archive_path=eff_archive, extra_workspace_paths=extra_tracked
            )
            atomic_write_bytes(
                report_json,
                (json.dumps(rep, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
            )
        return summary

    except Exception:
        for fp in reversed(newly_created_files):
            try:
                fp.unlink(missing_ok=True)
            except OSError:
                pass
        atomic_write_bytes(dev_staging_csv, backup_staging)
        atomic_write_bytes(reserve_state_json, backup_state)
        if backup_report is not None:
            atomic_write_bytes(report_json, backup_report)
        if backup_html is not None:
            atomic_write_bytes(review_html, backup_html)
        raise


def finalize_leziznet_indexes(
    *,
    confirm_review_completed: bool,
    approved_classes: list[str] = APPROVED_12_CLASSES,
    target_per_split: int = TARGET_PER_SPLIT,
    data_dir: Path = DATA_DIR,
    dev_staging_csv: Path = LEZIZNET_DEV_STAGING_CSV,
    test_pool_csv: Path = LEZIZNET_TEST_POOL_CSV,
    out_dev_cal_csv: Path = LEZIZNET_FINAL_DEV_CAL_CSV,
    out_dev_val_csv: Path = LEZIZNET_FINAL_DEV_VAL_CSV,
    out_test_manifest_csv: Path = LEZIZNET_FINAL_TEST_RESERVE_MANIFEST_CSV,
) -> dict[str, Any]:
    """
    Açık `--confirm-review-completed` kullanıcı onayı ile:
      1) 12 sınıfın tamamında `dev_cal=5` ve `dev_val=5` (`60 + 60 = 120`) insan onaylı (`approved`)
         kaydı ve `0` `pending_review` koşulunu doğrular,
      2) `dev_cal`, `dev_val` ve `test_reserve` arasında sıfır SHA-256, sıfır yakın-tekrar ve
         sıfır `group_id` çakışmasını yeniden denetler,
      3) Yalnızca onaylanan geliştirme indekslerini (`leziznet_ood_dev_cal.csv`,
         `leziznet_ood_dev_val.csv`) ve kilitli test rezerv manifestini
         (`leziznet_ood_test_reserve_manifest.csv`, `review_status='locked_unreviewed_phase5'`)
         üretir. Doğrulanmamış hiçbir test kaydı `approved` yapılmaz!
    """
    if not confirm_review_completed:
        raise FinalizationGateError(
            "Açık kullanıcı onayı (--confirm-review-completed) verilmeden finalize çalıştırılamaz!"
        )
    if not dev_staging_csv.is_file() or not test_pool_csv.is_file():
        raise FinalizationGateError("Staging veya kilitli test havuzu CSV dosyası eksik!")

    with open(dev_staging_csv, mode="r", encoding="utf-8-sig", newline="") as f:
        dev_rows = [dict(r) for r in csv.DictReader(f)]
    with open(test_pool_csv, mode="r", encoding="utf-8-sig", newline="") as f:
        test_rows = [dict(r) for r in csv.DictReader(f)]

    pending = [r["record_id"] for r in dev_rows if r["review_status"] == "pending_review"]
    if pending:
        raise FinalizationGateError(
            f"İncelenmemiş {len(pending)} adet 'pending_review' geliştirme kaydı var (örn. {pending[:5]})."
        )

    for r in dev_rows:
        abs_img = data_dir / r["image_path"]
        if not abs_img.is_file() or file_sha256(abs_img) != r["rgb_sha256"].lower():
            raise FinalizationGateError(f"Geliştirme görseli eksik veya SHA-256 bozuk: {r['record_id']}")

    cal_approved: list[dict[str, str]] = []
    val_approved: list[dict[str, str]] = []

    for cls_name in approved_classes:
        c_cal = [
            r
            for r in dev_rows
            if r["food_name"] == cls_name
            and r["target_split"] == "dev_cal"
            and r["review_status"] == "approved"
        ]
        c_val = [
            r
            for r in dev_rows
            if r["food_name"] == cls_name
            and r["target_split"] == "dev_val"
            and r["review_status"] == "approved"
        ]
        c_tst_primary = [
            r
            for r in test_rows
            if r["food_name"] == cls_name and r["pool_role"] == "primary_test_candidate"
        ]
        if len(c_cal) != target_per_split or len(c_val) != target_per_split:
            raise FinalizationGateError(
                f"Sınıf '{cls_name}' onaylı geliştirme kotası eksik: "
                f"dev_cal={len(c_cal)}/{target_per_split}, dev_val={len(c_val)}/{target_per_split}."
            )
        if len(c_tst_primary) != target_per_split:
            raise FinalizationGateError(
                f"Sınıf '{cls_name}' birincil kilitli test adayı sayısı hatalı: {len(c_tst_primary)}"
            )
        cal_approved.extend(c_cal)
        val_approved.extend(c_val)

    for tr in test_rows:
        if tr["review_status"] != "locked_unreviewed_phase5":
            raise FinalizationGateError(
                f"Kilitli test kaydı ({tr['record_id']}) Aşama 4'te onaylı veya değiştirilmiş olamaz!"
            )

    # Bölümler arası sıfır SHA-256 ve sıfır group_id kesişimi doğrulaması
    def _sha_set(rows: list[dict[str, str]]) -> set[str]:
        return {r["original_sha256"].lower() for r in rows} | {
            r["compat_rgb_sha256"].lower() for r in rows
        }

    cal_shas = _sha_set(cal_approved)
    val_shas = _sha_set(val_approved)
    tst_shas = _sha_set(test_rows)
    if (cal_shas & val_shas) or (cal_shas & tst_shas) or (val_shas & tst_shas):
        raise FinalizationGateError("dev_cal, dev_val ve test_reserve arasında SHA-256 çakışması tespit edildi!")

    cal_grps = {r["group_id"] for r in cal_approved}
    val_grps = {r["group_id"] for r in val_approved}
    tst_grps = {r["group_id"] for r in test_rows}
    if (cal_grps & val_grps) or (cal_grps & tst_grps) or (val_grps & tst_grps):
        raise FinalizationGateError("dev_cal, dev_val ve test_reserve arasında group_id sızıntısı tespit edildi!")

    def _to_final_dev_rows(src: list[dict[str, str]], split_tag: str) -> list[dict[str, str]]:
        ordered = sorted(src, key=lambda r: (APPROVED_12_CLASSES.index(r["food_name"]), r["record_id"]))
        return [
            {
                "record_id": r["record_id"],
                "calibration_split": split_tag,
                "split_type": "OOD",
                "ood_type": "near_ood_turkish",
                "label": r["food_name"],
                "class_slug": r["class_slug"],
                "group_mode": r["group_mode"],
                "group_id": r["group_id"],
                "source_dataset": "leziznet",
                "archive_member_path": r["archive_member_path"],
                "source": r["source"],
                "source_id": r["source_id"],
                "creator": r["creator"],
                "source_url": r["source_url"],
                "license": r["license"],
                "license_url": r["license_url"],
                "title": r["title"],
                "food_score": r["food_score"],
                "image_path": r["image_path"],
                "width": r["width"],
                "height": r["height"],
                "original_sha256": r["original_sha256"],
                "compat_rgb_sha256": r["compat_rgb_sha256"],
                "phash_64": r["phash_64"],
                "dhash_64": r["dhash_64"],
                "review_status": "approved",
                "reviewed_at_utc": r["reviewed_at_utc"],
            }
            for r in ordered
        ]

    final_cal = _to_final_dev_rows(cal_approved, "dev_cal")
    final_val = _to_final_dev_rows(val_approved, "dev_val")

    save_csv_atomic(final_cal, FINAL_DEV_CSV_COLUMNS, out_dev_cal_csv)
    save_csv_atomic(final_val, FINAL_DEV_CSV_COLUMNS, out_dev_val_csv)
    save_csv_atomic(test_rows, TEST_RESERVE_CSV_COLUMNS, out_test_manifest_csv)

    return {
        "dev_cal_approved_count": len(final_cal),
        "dev_val_approved_count": len(final_val),
        "test_reserve_primary_locked_count": sum(
            1 for r in test_rows if r["pool_role"] == "primary_test_candidate"
        ),
        "test_reserve_extra_locked_count": sum(
            1 for r in test_rows if r["pool_role"] == "reserve_test_candidate"
        ),
    }


def verify_existing_leziznet_state(
    *,
    data_dir: Path = DATA_DIR,
    dev_staging_csv: Path = LEZIZNET_DEV_STAGING_CSV,
    test_pool_csv: Path = LEZIZNET_TEST_POOL_CSV,
) -> dict[str, Any]:
    """Mevcut LezizNet staging ve kilitli test havuzunun bütünlüğünü çevrimdışı doğrular."""
    if not dev_staging_csv.is_file() or not test_pool_csv.is_file():
        raise FileNotFoundError("Doğrulanacak LezizNet staging veya test havuzu dosyası bulunamadı.")

    with open(dev_staging_csv, mode="r", encoding="utf-8-sig", newline="") as f:
        dev_rows = [dict(r) for r in csv.DictReader(f)]
    with open(test_pool_csv, mode="r", encoding="utf-8-sig", newline="") as f:
        test_rows = [dict(r) for r in csv.DictReader(f)]

    for r in dev_rows:
        if r["target_split"] not in ("dev_cal", "dev_val"):
            raise ValueError(f"Geliştirme staging içinde geçersiz split: {r['record_id']}")
        img_p = data_dir / r["image_path"]
        if not img_p.is_file() or file_sha256(img_p) != r["rgb_sha256"].lower():
            raise ValueError(f"Görsel eksik veya SHA-256 uyuşmazlığı: {r['record_id']}")

    for tr in test_rows:
        if tr["review_status"] != "locked_unreviewed_phase5":
            raise ValueError(f"Test rezerv kaydı kilitli durumda değil: {tr['record_id']}")

    dev_grps = {r["group_id"] for r in dev_rows}
    tst_grps = {r["group_id"] for r in test_rows}
    if dev_grps & tst_grps:
        raise ValueError("Geliştirme ve test rezerv havuzları arasında group_id çakışması!")

    return {
        "dev_staging_count": len(dev_rows),
        "dev_status_counts": dict(sorted(Counter(r["review_status"] for r in dev_rows).items())),
        "test_pool_total_locked": len(test_rows),
    }


# ── CLI Giriş Noktası ─────────────────────────────────────────────────────────


def snapshot_protected_10_csvs() -> dict[str, str]:
    return {str(p): file_sha256(p) for p in PROTECTED_10_CSVS if p.is_file()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NutriAI Alt Aşama 4A.3 — LezizNet Türk Mutfağı OOD Veri Hazırlama Betiği"
    )
    parser.add_argument(
        "--mode",
        choices=("prepare", "sync-review", "finalize", "verify-only"),
        default="prepare",
    )
    parser.add_argument(
        "--archive-path",
        type=Path,
        default=DEFAULT_LEZIZNET_ARCHIVE_PATH,
        help="Yerel LezizNet .tar.gz arşiv yolu (varsayılan: $HOME/Downloads/1782763696129-LezizNet.tar.gz)",
    )
    parser.add_argument(
        "--expected-archive-sha256",
        type=str,
        default=EXPECTED_REAL_ARCHIVE_SHA256,
        help="Arşiv bütünlük doğrulaması için beklenen SHA-256 özeti.",
    )
    parser.add_argument(
        "--group-mode",
        choices=(APPROVED_GROUP_MODE,),
        default=APPROVED_GROUP_MODE,
        help="Onaylanan küresel (12 sınıf arası) çekim serisi grup izolasyon politikası ('creator_series').",
    )
    parser.add_argument(
        "--stage-classes",
        type=str,
        default="",
        help="İsteğe bağlı virgülle ayrılmış öncelikli sınıf alt kümesi (örn. 'poğaça,kokoreç'). Boşsa 12 sınıf öncelik sırasıyla hazırlanır.",
    )
    parser.add_argument("--decisions-csv", type=Path, default=None)
    parser.add_argument("--allow-decision-override", action="store_true")
    parser.add_argument("--confirm-review-completed", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protected_before = snapshot_protected_10_csvs()

    stage_subset = (
        [x.strip() for x in args.stage_classes.split(",") if x.strip()]
        if args.stage_classes.strip()
        else None
    )

    if args.mode == "prepare":
        rep = prepare_leziznet_staging(
            archive_path=args.archive_path,
            expected_archive_sha256=args.expected_archive_sha256,
            stage_classes=stage_subset,
            group_mode=args.group_mode,
        )
        print(
            f"LezizNet geliştirme aday hazırlama tamamlandı: "
            f"aktif_dev={rep['total_staged_dev_images']}, "
            f"yeni_çıkarılan={rep['newly_extracted_dev_images']}, "
            f"leziznet_disk={rep['disk_usage']['leziznet_workspace_mb']} MB"
        )
    elif args.mode == "sync-review":
        if args.decisions_csv is None:
            raise ValueError("--mode sync-review için --decisions-csv zorunludur.")
        res = sync_review_and_replenish(
            decisions_csv=args.decisions_csv,
            allow_decision_override=args.allow_decision_override,
            archive_path=args.archive_path,
            expected_archive_sha256=args.expected_archive_sha256,
        )
        print(f"İnceleme senkronizasyonu tamamlandı: {res['status_counts']}, yeni_yedek={res['newly_replenished_count']}")
    elif args.mode == "finalize":
        res = finalize_leziznet_indexes(
            confirm_review_completed=args.confirm_review_completed,
        )
        print(f"Nihai geliştirme indeksleri ve kilitli test manifesti oluşturuldu: {res}")
    elif args.mode == "verify-only":
        res = verify_existing_leziznet_state()
        print(f"Çevrimdışı doğrulama başarılı: {res}")

    protected_after = snapshot_protected_10_csvs()
    if protected_before != protected_after:
        raise AssertionError("Korunan mevcut proje CSV dosyalarından birinin SHA-256 değeri değişti!")

    return 0


if __name__ == "__main__":
    sys.exit(main())
