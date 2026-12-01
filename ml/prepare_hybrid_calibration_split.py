#!/usr/bin/env python3
"""
NutriAI — Alt Aşama 4A.1: Hibrit Kalibrasyon ve Doğrulama Veri Bölme Betiği
===========================================================================
Bu betik, mevcut geliştirme veri indekslerini ('ml/data/clean_eval_25.csv' ve
'ml/data/ood_eval_25.csv') sabit rastgelelik tohumu (seed=42) ile deterministik
ve sınıf-dengeli (stratified) biçimde iki geliştirme alt kümesine ayırır:

  - dev_cal (Kalibrasyon Kümesi) : 572 ID + 300 OOD = 872 kayıt
  - dev_val (Doğrulama Kümesi)   : 573 ID + 300 OOD = 873 kayıt

Bilimsel Metodoloji Notu:
  Kaynak kümelerden 'clean_eval_25.csv' MobileNetV3-Small model seçiminde (Epoch 9),
  'ood_eval_25.csv' ise önceki OOD skor keşif analizlerinde kullanılmıştır. Bu nedenle
  'dev_cal' ve 'dev_val' YALNIZCA geliştirme/kalibrasyon amaçlı alt kümelerdir;
  bağımsız nihai test kümesi değildir. Nihai bağımsız test değerlendirmesi
  dokunulmamış 'test' bölümü üzerinde Aşama 5'te gerçekleştirilecektir.

Güvenlik ve Bütünlük İlkeleri:
  1. Bağımsız 'test' Arrow dosyasına kesinlikle dokunulmaz; hiçbir model çıkarımı
     çalıştırılmaz ve ağ bağlantısı kurulmaz.
  2. Mevcut hiçbir dosya değiştirilmez. Kaynak CSV dosyalarının işlem öncesi ve
     işlem sonrası SHA-256 özetleri karşılaştırılır.
  3. Hedef çıktı dosyalarından herhangi biri önceden mevcutsa üzerine YAZILMAZ
     (işletim sistemi düzeyinde 'x' / özel oluşturma kipi kullanılır).
  4. '--verify-existing' bayrağı ile mevcut çıktı dosyalarının üzerine yazılmadan,
     aynı seed ile bellekte yeniden üretilen bölme planıyla bayt-birebir determinizm
     doğrulaması yapılabilir.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys
from typing import Any

# ── Sabitler ve Dosya Yolları ─────────────────────────────────────────────────

SEED = 42

TARGET_CAL_ID = 572
TARGET_VAL_ID = 573
TARGET_CAL_OOD = 300
TARGET_VAL_OOD = 300
TARGET_OOD_PER_CLASS_CAL = 30
TARGET_OOD_PER_CLASS_VAL = 30

ML_DIR = Path(__file__).resolve().parent
DATA_DIR = ML_DIR / "data"
OUTPUTS_DIR = ML_DIR / "outputs"

ID_EVAL_CSV = DATA_DIR / "clean_eval_25.csv"
OOD_EVAL_CSV = DATA_DIR / "ood_eval_25.csv"

# Salt okunur çapraz doğrulama referans dosyaları (varsa kullanılır, değiştirilmez)
ID_TRAIN_CSV = DATA_DIR / "clean_train_25.csv"
TF25_DATASET_INFO = (
    DATA_DIR
    / "hf_cache"
    / "yunusserhat___turkish_foods-25"
    / "default"
    / "0.0.0"
    / "3e5026a17d14df81a25f0b6cdb16a58301fbb83c"
    / "dataset_info.json"
)
EXISTING_PREDICTIONS_CSV = OUTPUTS_DIR / "ood_25class_600_predictions.csv"

# İzin verilen 3 çıktı dosyası
HYBRID_CAL_DIR = DATA_DIR / "hybrid_calibration"
DEV_CAL_CSV = HYBRID_CAL_DIR / "dev_cal.csv"
DEV_VAL_CSV = HYBRID_CAL_DIR / "dev_val.csv"
SPLIT_REPORT_JSON = OUTPUTS_DIR / "hybrid_calibration_split_report.json"

EXPECTED_25_CLASSES = sorted(
    [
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
)

EXPECTED_OOD_CATEGORIES = {
    "caesar_salad": "near_ood",
    "french_fries": "far_ood",
    "hamburger": "far_ood",
    "hot_dog": "far_ood",
    "lasagna": "near_ood",
    "pizza": "far_ood",
    "spaghetti_bolognese": "near_ood",
    "sushi": "far_ood",
    "tacos": "far_ood",
    "waffles": "far_ood",
}

OUTPUT_CSV_COLUMNS = [
    "record_id",
    "calibration_split",
    "split_type",
    "ood_type",
    "label",
    "source_dataset",
    "source_split",
    "source_csv",
    "original_index",
    "image_path",
    "sha256",
]

HEX_CHARS = frozenset("0123456789abcdef")


# ── Yardımcı Doğrulama Fonksiyonları ──────────────────────────────────────────


def file_sha256(path: Path) -> str:
    """Dosyanın ham baytları üzerinden SHA-256 özetini hesaplar."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def bytes_sha256(data: bytes) -> str:
    """Bellekteki bayt dizisinin SHA-256 özetini hesaplar."""
    return hashlib.sha256(data).hexdigest()


def is_valid_sha256_hex(val: str) -> bool:
    """64 karakterlik küçük harf onaltılık SHA-256 biçimini doğrular."""
    return len(val) == 64 and all(ch in HEX_CHARS for ch in val)


def load_and_verify_id_source(csv_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    ml/data/clean_eval_25.csv dosyasının şemasını, sınıf kümesini, indeks sınırlarını
    ve mevcut hash bütünlüğünü doğrular (Arrow test dosyasına dokunulmaz).
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"ID kaynak CSV bulunamadı: {csv_path}")

    expected_cols = ["original_index", "label", "sha256"]
    records: list[dict[str, Any]] = []
    seen_indices: set[int] = set()
    seen_shas: set[str] = set()

    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_cols:
            raise ValueError(
                f"{csv_path.name} sütun şeması beklenenle uyuşmuyor: "
                f"beklenen={expected_cols}, alınan={reader.fieldnames}"
            )

        for row_num, row in enumerate(reader, start=2):
            raw_idx = (row.get("original_index") or "").strip()
            label = (row.get("label") or "").strip()
            sha = (row.get("sha256") or "").strip()

            if not raw_idx or not label or not sha:
                raise ValueError(f"{csv_path.name} satır {row_num}: boş alan bulundu.")

            orig_idx = int(raw_idx)
            if orig_idx < 0:
                raise ValueError(f"{csv_path.name} satır {row_num}: negatif original_index.")
            if orig_idx in seen_indices:
                raise ValueError(
                    f"{csv_path.name} satır {row_num}: tekrarlanan original_index={orig_idx}."
                )
            if label not in EXPECTED_25_CLASSES:
                raise ValueError(
                    f"{csv_path.name} satır {row_num}: geçersiz 25-sınıf etiketi '{label}'."
                )
            if not is_valid_sha256_hex(sha):
                raise ValueError(
                    f"{csv_path.name} satır {row_num}: geçersiz SHA-256 formatı '{sha}'."
                )
            if sha in seen_shas:
                raise ValueError(
                    f"{csv_path.name} satır {row_num}: tekrarlanan SHA-256 '{sha}'."
                )

            seen_indices.add(orig_idx)
            seen_shas.add(sha)

            records.append(
                {
                    "record_id": f"tf25_eval:{orig_idx}",
                    "split_type": "ID",
                    "ood_type": "id",
                    "label": label,
                    "source_dataset": "yunusserhat/TurkishFoods-25",
                    "source_split": "eval",
                    "source_csv": "ml/data/clean_eval_25.csv",
                    "original_index": orig_idx,
                    "image_path": "",
                    "sha256": sha,
                }
            )

    if len(records) != TARGET_CAL_ID + TARGET_VAL_ID:
        raise ValueError(
            f"clean_eval_25.csv beklenen {TARGET_CAL_ID + TARGET_VAL_ID} kayıt yerine "
            f"{len(records)} kayıt içeriyor."
        )

    found_classes = sorted({r["label"] for r in records})
    if found_classes != EXPECTED_25_CLASSES:
        raise ValueError("clean_eval_25.csv içinde 25 sınıfın tamamı bulunamadı.")

    # Metadata üzerinden ek çapraz doğrulamalar (Arrow dosyaları açılmaz)
    hf_eval_num_examples = None
    if TF25_DATASET_INFO.is_file():
        ds_info = json.loads(TF25_DATASET_INFO.read_text(encoding="utf-8"))
        hf_eval_num_examples = ds_info.get("splits", {}).get("eval", {}).get("num_examples")
        if isinstance(hf_eval_num_examples, int):
            out_of_range = [
                r["original_index"]
                for r in records
                if r["original_index"] >= hf_eval_num_examples
            ]
            if out_of_range:
                raise ValueError(
                    f"clean_eval_25.csv içinde eval sınırını ({hf_eval_num_examples}) "
                    f"aşan indeksler var: {out_of_range[:5]}"
                )

    predictions_cross_checked = False
    if EXISTING_PREDICTIONS_CSV.is_file():
        with open(EXISTING_PREDICTIONS_CSV, mode="r", encoding="utf-8", newline="") as pf:
            pred_id_tuples = {
                (int(r["original_index"]), r["true_label"], r["sha256"])
                for r in csv.DictReader(pf)
                if r.get("split_type") == "ID"
            }
        src_id_tuples = {
            (r["original_index"], r["label"], r["sha256"]) for r in records
        }
        if pred_id_tuples != src_id_tuples:
            raise ValueError(
                "clean_eval_25.csv kayıtları ood_25class_600_predictions.csv içindeki "
                "ID kayıtlarıyla birebir eşleşmiyor!"
            )
        predictions_cross_checked = True

    meta = {
        "schema_columns": expected_cols,
        "total_records": len(records),
        "unique_original_indices": len(seen_indices),
        "unique_sha256_count": len(seen_shas),
        "min_original_index": min(seen_indices),
        "max_original_index": max(seen_indices),
        "hf_eval_split_upper_bound_verified": hf_eval_num_examples is not None,
        "hf_eval_split_num_examples": hf_eval_num_examples,
        "cross_checked_with_ood_25class_600_predictions_csv": predictions_cross_checked,
        "pixel_rehash_performed_in_this_step": False,
        "hash_trust_note": (
            "clean_eval_25.csv içindeki 1.145 SHA-256 değeri 64 haneli küçük harf hex "
            "biçimindedir, tekildir ve ood_25class_600_predictions.csv ile birebir "
            "örtüşmektedir. Bu adımda Arrow dosyaları açılmadığından ham pikselden "
            "yeniden hash hesaplaması yapılmamış; prepare_25class_dataset.py ve "
            "train_25class.py tarafından doğrulanmış mevcut RGB-PNG SHA-256 değerleri "
            "kullanılmıştır."
        ),
    }
    return records, meta


def load_and_verify_ood_source(
    csv_path: Path,
    base_data_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    ml/data/ood_eval_25.csv dosyasının şemasını, 10 OOD kategorisini, yerel PNG
    dosyalarının varlığını ve diskteki dosyaların birebir SHA-256 özetlerini doğrular.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"OOD kaynak CSV bulunamadı: {csv_path}")

    expected_cols = ["original_index", "label", "sha256", "ood_type", "image_path"]
    records: list[dict[str, Any]] = []
    seen_indices: set[int] = set()
    seen_shas: set[str] = set()
    seen_paths: set[str] = set()
    disk_sha_verified_count = 0

    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_cols:
            raise ValueError(
                f"{csv_path.name} sütun şeması beklenenle uyuşmuyor: "
                f"beklenen={expected_cols}, alınan={reader.fieldnames}"
            )

        for row_num, row in enumerate(reader, start=2):
            raw_idx = (row.get("original_index") or "").strip()
            label = (row.get("label") or "").strip()
            sha = (row.get("sha256") or "").strip()
            ood_type = (row.get("ood_type") or "").strip()
            img_rel_path = (row.get("image_path") or "").strip()

            if not raw_idx or not label or not sha or not ood_type or not img_rel_path:
                raise ValueError(f"{csv_path.name} satır {row_num}: boş alan bulundu.")

            orig_idx = int(raw_idx)
            if orig_idx < 0:
                raise ValueError(f"{csv_path.name} satır {row_num}: negatif original_index.")
            if orig_idx in seen_indices:
                raise ValueError(
                    f"{csv_path.name} satır {row_num}: tekrarlanan original_index={orig_idx}."
                )
            if label not in EXPECTED_OOD_CATEGORIES:
                raise ValueError(
                    f"{csv_path.name} satır {row_num}: beklenmeyen OOD kategorisi '{label}'."
                )
            expected_ood_type = EXPECTED_OOD_CATEGORIES[label]
            if ood_type != expected_ood_type:
                raise ValueError(
                    f"{csv_path.name} satır {row_num}: '{label}' için beklenen "
                    f"ood_type='{expected_ood_type}', alınan='{ood_type}'."
                )
            if not is_valid_sha256_hex(sha):
                raise ValueError(
                    f"{csv_path.name} satır {row_num}: geçersiz SHA-256 formatı '{sha}'."
                )
            if sha in seen_shas:
                raise ValueError(
                    f"{csv_path.name} satır {row_num}: tekrarlanan SHA-256 '{sha}'."
                )
            if img_rel_path in seen_paths:
                raise ValueError(
                    f"{csv_path.name} satır {row_num}: tekrarlanan image_path '{img_rel_path}'."
                )

            full_img_path = base_data_dir / img_rel_path
            if not full_img_path.is_file():
                raise FileNotFoundError(
                    f"{csv_path.name} satır {row_num}: yerel OOD PNG bulunamadı: {full_img_path}"
                )

            actual_file_sha = file_sha256(full_img_path)
            if actual_file_sha != sha:
                raise ValueError(
                    f"{csv_path.name} satır {row_num}: PNG dosya SHA-256 uyuşmazlığı "
                    f"({img_rel_path}): beklenen={sha}, disk={actual_file_sha}"
                )
            disk_sha_verified_count += 1

            seen_indices.add(orig_idx)
            seen_shas.add(sha)
            seen_paths.add(img_rel_path)

            records.append(
                {
                    "record_id": f"food101_train:{orig_idx}",
                    "split_type": "OOD",
                    "ood_type": ood_type,
                    "label": label,
                    "source_dataset": "ethz/food101",
                    "source_split": "train",
                    "source_csv": "ml/data/ood_eval_25.csv",
                    "original_index": orig_idx,
                    "image_path": img_rel_path,
                    "sha256": sha,
                }
            )

    if len(records) != TARGET_CAL_OOD + TARGET_VAL_OOD:
        raise ValueError(
            f"ood_eval_25.csv beklenen {TARGET_CAL_OOD + TARGET_VAL_OOD} kayıt yerine "
            f"{len(records)} kayıt içeriyor."
        )

    counts_by_cat = Counter(r["label"] for r in records)
    expected_total_per_cat = TARGET_OOD_PER_CLASS_CAL + TARGET_OOD_PER_CLASS_VAL
    for cat in sorted(EXPECTED_OOD_CATEGORIES):
        if counts_by_cat[cat] != expected_total_per_cat:
            raise ValueError(
                f"OOD kategorisi '{cat}' için beklenen {expected_total_per_cat} kayıt "
                f"yerine {counts_by_cat[cat]} kayıt bulundu."
            )

    meta = {
        "schema_columns": expected_cols,
        "total_records": len(records),
        "unique_original_indices": len(seen_indices),
        "unique_sha256_count": len(seen_shas),
        "unique_image_paths": len(seen_paths),
        "min_original_index": min(seen_indices),
        "max_original_index": max(seen_indices),
        "disk_png_existence_verified_count": disk_sha_verified_count,
        "disk_png_byte_sha256_verified_count": disk_sha_verified_count,
        "hash_trust_note": (
            "600 OOD kaydının tamamı için ml/data/ood_images_25/ altındaki yerel PNG "
            "dosyalarının varlığı ve ham dosya baytlarının CSV içindeki sha256 sütunuyla "
            "birebir eşleştiği doğrulanmıştır (600/600)."
        ),
    }
    return records, meta


def verify_train_disjointness(
    id_records: list[dict[str, Any]],
    ood_records: list[dict[str, Any]],
    train_csv_path: Path,
) -> dict[str, Any]:
    """clean_train_25.csv ile sıfır SHA-256 kesişimi olduğunu doğrular."""
    if not train_csv_path.is_file():
        return {
            "checked": False,
            "train_csv_found": False,
            "note": "clean_train_25.csv bulunamadığı için eğitim kesişim denetimi yapılamadı.",
        }

    with open(train_csv_path, mode="r", encoding="utf-8", newline="") as f:
        train_shas = {
            (r.get("sha256") or "").strip()
            for r in csv.DictReader(f)
            if (r.get("sha256") or "").strip()
        }

    id_shas = {r["sha256"] for r in id_records}
    ood_shas = {r["sha256"] for r in ood_records}

    id_train_overlap = len(id_shas & train_shas)
    ood_train_overlap = len(ood_shas & train_shas)
    if id_train_overlap > 0 or ood_train_overlap > 0:
        raise ValueError(
            f"Kritik veri sızıntısı: ID∩Train={id_train_overlap}, OOD∩Train={ood_train_overlap}"
        )

    return {
        "checked": True,
        "train_csv_path": "ml/data/clean_train_25.csv",
        "train_unique_sha256_count": len(train_shas),
        "id_vs_train_sha256_overlap": id_train_overlap,
        "ood_vs_train_sha256_overlap": ood_train_overlap,
    }


# ── Deterministik Stratified Bölme Motoru ─────────────────────────────────────


def build_stratified_split(
    id_records: list[dict[str, Any]],
    ood_records: list[dict[str, Any]],
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """
    Sabit seed kullanarak deterministik, sınıf-dengeli (stratified) dev_cal ve
    dev_val listelerini üretir.

    Algoritma:
      1. Her sınıfın kayıtları kanonik olarak (original_index, sha256) sırasına dizilir.
      2. ID tarafında çift sayılı 16 sınıf tam ortadan (n // 2, n // 2) bölünür.
         Tek sayılı 9 sınıf için toplam ID hedefini (572 dev_cal, 573 dev_val) tam
         tutturmak üzere tek sınıflar listesi seed=42 RNG ile karıştırılır; ilk 4 tek
         sınıf dev_cal'a (n // 2 + 1), kalan 5 tek sınıf dev_val'a (n // 2 + 1) verir.
         Böylece 25 sınıfın tamamında |dev_cal - dev_val| <= 1 dengesi korunur.
      3. OOD tarafında 10 kategorinin her biri 60 örnek içerdiğinden tam olarak
         30 dev_cal ve 30 dev_val örneğine bölünür.
      4. Çıktı satırları deterministik dosya düzeni için (split_type, label, original_index)
         sırasına dizilir.
    """
    rng = random.Random(seed)

    id_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in id_records:
        id_by_class[rec["label"]].append(rec)

    sorted_id_classes = sorted(id_by_class.keys())
    odd_id_classes = [c for c in sorted_id_classes if len(id_by_class[c]) % 2 == 1]

    base_cal_sum = sum(len(id_by_class[c]) // 2 for c in sorted_id_classes)
    extra_needed_for_cal = TARGET_CAL_ID - base_cal_sum
    if extra_needed_for_cal < 0 or extra_needed_for_cal > len(odd_id_classes):
        raise ValueError(
            f"Hedef dev_cal ID sayısı ({TARGET_CAL_ID}) katmanlı yarı-bölmeyle "
            f"uyumsuz (taban={base_cal_sum}, tek sınıf sayısı={len(odd_id_classes)})."
        )

    shuffled_odd_classes = list(odd_id_classes)
    rng.shuffle(shuffled_odd_classes)
    odd_classes_with_cal_extra = set(shuffled_odd_classes[:extra_needed_for_cal])

    dev_cal: list[dict[str, Any]] = []
    dev_val: list[dict[str, Any]] = []

    for cls_name in sorted_id_classes:
        cls_items = sorted(
            id_by_class[cls_name],
            key=lambda r: (r["original_index"], r["sha256"]),
        )
        rng.shuffle(cls_items)
        n_cal = len(cls_items) // 2 + (1 if cls_name in odd_classes_with_cal_extra else 0)

        for item in cls_items[:n_cal]:
            dev_cal.append({**item, "calibration_split": "dev_cal"})
        for item in cls_items[n_cal:]:
            dev_val.append({**item, "calibration_split": "dev_val"})

    ood_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in ood_records:
        ood_by_cat[rec["label"]].append(rec)

    for cat_name in sorted(ood_by_cat.keys()):
        cat_items = sorted(
            ood_by_cat[cat_name],
            key=lambda r: (r["original_index"], r["sha256"]),
        )
        rng.shuffle(cat_items)

        for item in cat_items[:TARGET_OOD_PER_CLASS_CAL]:
            dev_cal.append({**item, "calibration_split": "dev_cal"})
        for item in cat_items[TARGET_OOD_PER_CLASS_CAL:]:
            dev_val.append({**item, "calibration_split": "dev_val"})

    sort_key = lambda r: (0 if r["split_type"] == "ID" else 1, r["label"], r["original_index"])
    dev_cal.sort(key=sort_key)
    dev_val.sort(key=sort_key)

    allocation_meta = {
        "seed": seed,
        "odd_id_class_count": len(odd_id_classes),
        "odd_id_classes_sorted": odd_id_classes,
        "odd_id_classes_assigned_ceil_to_dev_cal": sorted(odd_classes_with_cal_extra),
        "odd_id_classes_assigned_ceil_to_dev_val": sorted(
            set(odd_id_classes) - odd_classes_with_cal_extra
        ),
    }
    return dev_cal, dev_val, allocation_meta


# ── Kapsamlı Bütünlük Doğrulamaları ve Serileştirme ───────────────────────────


def validate_split_integrity(
    source_id: list[dict[str, Any]],
    source_ood: list[dict[str, Any]],
    dev_cal: list[dict[str, Any]],
    dev_val: list[dict[str, Any]],
) -> dict[str, Any]:
    """Bölme çıktıları üzerinde tüm zorunlu veri bütünlüğü kurallarını doğrular."""
    all_source = source_id + source_ood
    all_split = dev_cal + dev_val

    cal_ids = [r["record_id"] for r in dev_cal]
    val_ids = [r["record_id"] for r in dev_val]
    src_ids = [r["record_id"] for r in all_source]

    if len(cal_ids) != len(set(cal_ids)):
        raise AssertionError("dev_cal içinde mükerrer record_id bulundu!")
    if len(val_ids) != len(set(val_ids)):
        raise AssertionError("dev_val içinde mükerrer record_id bulundu!")

    id_overlap = set(cal_ids) & set(val_ids)
    if id_overlap:
        raise AssertionError(f"dev_cal ve dev_val arasında record_id çakışması: {id_overlap}")

    if set(cal_ids) | set(val_ids) != set(src_ids) or len(all_split) != len(all_source):
        raise AssertionError("Kaynak kayıtlarla bölünen kayıtlar arasında birebir örtenlik bozuldu!")

    cal_shas = [r["sha256"] for r in dev_cal]
    val_shas = [r["sha256"] for r in dev_val]
    if len(cal_shas) != len(set(cal_shas)) or len(val_shas) != len(set(val_shas)):
        raise AssertionError("Bölüm içinde tekrarlanan SHA-256 tespit edildi!")

    sha_overlap = set(cal_shas) & set(val_shas)
    if sha_overlap:
        raise AssertionError(
            f"dev_cal ve dev_val arasında {len(sha_overlap)} adet SHA-256 çakışması var!"
        )

    id_source_shas = {r["sha256"] for r in source_id}
    ood_source_shas = {r["sha256"] for r in source_ood}
    if id_source_shas & ood_source_shas:
        raise AssertionError("ID ve OOD kaynak kümeleri arasında SHA-256 çakışması var!")

    # Her kaydın tüm kaynak alanlarının değişmeden korunduğunu doğrula
    src_by_id = {r["record_id"]: r for r in all_source}
    for row in dev_cal:
        if row["calibration_split"] != "dev_cal":
            raise AssertionError("dev_cal içinde yanlış calibration_split etiketi!")
        orig = src_by_id[row["record_id"]]
        for k, v in orig.items():
            if row[k] != v:
                raise AssertionError(f"Kayıt alanı bozuldu ({row['record_id']}.{k})!")

    for row in dev_val:
        if row["calibration_split"] != "dev_val":
            raise AssertionError("dev_val içinde yanlış calibration_split etiketi!")
        orig = src_by_id[row["record_id"]]
        for k, v in orig.items():
            if row[k] != v:
                raise AssertionError(f"Kayıt alanı bozuldu ({row['record_id']}.{k})!")

    cal_id_rows = [r for r in dev_cal if r["split_type"] == "ID"]
    val_id_rows = [r for r in dev_val if r["split_type"] == "ID"]
    cal_ood_rows = [r for r in dev_cal if r["split_type"] == "OOD"]
    val_ood_rows = [r for r in dev_val if r["split_type"] == "OOD"]

    if len(cal_id_rows) != TARGET_CAL_ID or len(val_id_rows) != TARGET_VAL_ID:
        raise AssertionError(
            f"ID sayıları hedefle uyuşmuyor: cal={len(cal_id_rows)}, val={len(val_id_rows)}"
        )
    if len(cal_ood_rows) != TARGET_CAL_OOD or len(val_ood_rows) != TARGET_VAL_OOD:
        raise AssertionError(
            f"OOD sayıları hedefle uyuşmuyor: cal={len(cal_ood_rows)}, val={len(val_ood_rows)}"
        )

    # 25 ID sınıfının her iki kümede temsili ve toplam korunumu
    src_id_counts = Counter(r["label"] for r in source_id)
    cal_id_counts = Counter(r["label"] for r in cal_id_rows)
    val_id_counts = Counter(r["label"] for r in val_id_rows)

    id_distribution: dict[str, dict[str, int]] = {}
    for cls_name in EXPECTED_25_CLASSES:
        c_cal = cal_id_counts[cls_name]
        c_val = val_id_counts[cls_name]
        c_tot = src_id_counts[cls_name]
        if c_cal <= 0 or c_val <= 0:
            raise AssertionError(f"ID sınıfı '{cls_name}' her iki bölümde temsil edilmiyor!")
        if c_cal + c_val != c_tot:
            raise AssertionError(f"ID sınıfı '{cls_name}' toplamı korunmadı!")
        if abs(c_cal - c_val) > 1:
            raise AssertionError(f"ID sınıfı '{cls_name}' dengesiz bölündü: {c_cal} vs {c_val}")
        id_distribution[cls_name] = {
            "source_total": c_tot,
            "dev_cal": c_cal,
            "dev_val": c_val,
        }

    # 10 OOD kategorisinin 30/30 dengesi
    src_ood_counts = Counter(r["label"] for r in source_ood)
    cal_ood_counts = Counter(r["label"] for r in cal_ood_rows)
    val_ood_counts = Counter(r["label"] for r in val_ood_rows)

    ood_distribution: dict[str, dict[str, Any]] = {}
    for cat_name, expected_type in sorted(EXPECTED_OOD_CATEGORIES.items()):
        o_cal = cal_ood_counts[cat_name]
        o_val = val_ood_counts[cat_name]
        o_tot = src_ood_counts[cat_name]
        if o_cal != TARGET_OOD_PER_CLASS_CAL or o_val != TARGET_OOD_PER_CLASS_VAL:
            raise AssertionError(
                f"OOD kategorisi '{cat_name}' 30/30 hedefini sağlamıyor: {o_cal}/{o_val}"
            )
        if o_cal + o_val != o_tot:
            raise AssertionError(f"OOD kategorisi '{cat_name}' toplamı korunmadı!")
        ood_distribution[cat_name] = {
            "ood_type": expected_type,
            "source_total": o_tot,
            "dev_cal": o_cal,
            "dev_val": o_val,
        }

    cal_ood_types = Counter(r["ood_type"] for r in cal_ood_rows)
    val_ood_types = Counter(r["ood_type"] for r in val_ood_rows)

    return {
        "counts": {
            "dev_cal": {
                "id": len(cal_id_rows),
                "ood": len(cal_ood_rows),
                "far_ood": cal_ood_types["far_ood"],
                "near_ood": cal_ood_types["near_ood"],
                "total": len(dev_cal),
            },
            "dev_val": {
                "id": len(val_id_rows),
                "ood": len(val_ood_rows),
                "far_ood": val_ood_types["far_ood"],
                "near_ood": val_ood_types["near_ood"],
                "total": len(dev_val),
            },
            "combined": {
                "id": len(cal_id_rows) + len(val_id_rows),
                "ood": len(cal_ood_rows) + len(val_ood_rows),
                "far_ood": cal_ood_types["far_ood"] + val_ood_types["far_ood"],
                "near_ood": cal_ood_types["near_ood"] + val_ood_types["near_ood"],
                "total": len(all_split),
            },
        },
        "id_per_class": id_distribution,
        "ood_per_category": ood_distribution,
        "integrity_checks": {
            "zero_record_id_overlap": True,
            "zero_sha256_overlap_cal_vs_val": True,
            "zero_sha256_overlap_id_vs_ood": True,
            "no_duplicate_or_missing_records": True,
            "each_source_record_used_exactly_once": True,
            "total_record_count_preserved": True,
            "labels_and_ood_types_preserved": True,
            "all_25_id_classes_in_both_splits": True,
            "all_10_ood_categories_balanced_30_30": True,
        },
    }


def serialize_records_to_csv_bytes(records: list[dict[str, Any]]) -> bytes:
    """Kayıt listesini LF satır sonlu deterministik UTF-8 CSV baytlarına dönüştürür."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(
        buf,
        fieldnames=OUTPUT_CSV_COLUMNS,
        lineterminator="\n",
    )
    writer.writeheader()
    for row in records:
        writer.writerow({col: row[col] for col in OUTPUT_CSV_COLUMNS})
    return buf.getvalue().encode("utf-8")


def write_exclusive_bytes(path: Path, content: bytes) -> None:
    """Dosya mevcutsa asla üzerine yazmadan ('xb' kipi) baytları diske yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode="xb") as f:
        f.write(content)


# ── Ana Çalışma Akışı ─────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NutriAI Alt Aşama 4A.1 — Deterministik Hibrit Kalibrasyon/Doğrulama Bölme"
    )
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help=(
            "Hiçbir dosyayı yazmadan veya değiştirmeden, aynı seed=42 ile bellekte "
            "bölme planını yeniden üretir ve diskteki mevcut dev_cal.csv / dev_val.csv "
            "dosyalarıyla bayt-birebir determinizmi doğrular."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    target_files = [DEV_CAL_CSV, DEV_VAL_CSV, SPLIT_REPORT_JSON]
    if not args.verify_existing:
        pre_existing = [str(p) for p in target_files if p.exists()]
        if pre_existing:
            print(
                "HATA: Hedef çıktı dosyalarından bazıları zaten mevcut; üzerine yazma "
                f"engellendi: {pre_existing}",
                file=sys.stderr,
            )
            return 1
    else:
        missing = [str(p) for p in target_files if not p.is_file()]
        if missing:
            print(
                f"HATA: --verify-existing için beklenen çıktı dosyaları bulunamadı: {missing}",
                file=sys.stderr,
            )
            return 1

    # 1. İşlem öncesi kaynak dosya SHA-256 özetleri
    pre_source_hashes = {
        "clean_eval_25_csv": file_sha256(ID_EVAL_CSV),
        "ood_eval_25_csv": file_sha256(OOD_EVAL_CSV),
    }

    # 2. Kaynak indeksleri yükle ve doğrula
    id_records, id_meta = load_and_verify_id_source(ID_EVAL_CSV)
    ood_records, ood_meta = load_and_verify_ood_source(OOD_EVAL_CSV, DATA_DIR)
    train_disjoint_meta = verify_train_disjointness(id_records, ood_records, ID_TRAIN_CSV)

    # Ham original_index çakışması analizi (bilgi ve şeffaflık için)
    raw_id_indices = {r["original_index"] for r in id_records}
    raw_ood_indices = {r["original_index"] for r in ood_records}
    raw_index_overlap_count = len(raw_id_indices & raw_ood_indices)

    # 3. Birinci ve ikinci bağımsız çalışma ile bellek içi determinizm kontrolü
    dev_cal_1, dev_val_1, alloc_meta_1 = build_stratified_split(id_records, ood_records, seed=SEED)
    dev_cal_2, dev_val_2, alloc_meta_2 = build_stratified_split(id_records, ood_records, seed=SEED)

    cal_bytes_1 = serialize_records_to_csv_bytes(dev_cal_1)
    val_bytes_1 = serialize_records_to_csv_bytes(dev_val_1)
    cal_bytes_2 = serialize_records_to_csv_bytes(dev_cal_2)
    val_bytes_2 = serialize_records_to_csv_bytes(dev_val_2)

    if cal_bytes_1 != cal_bytes_2 or val_bytes_1 != val_bytes_2 or alloc_meta_1 != alloc_meta_2:
        raise AssertionError("Bellek içi determinizm kontrolü başarısız oldu!")

    # 4. Tüm veri bütünlüğü kurallarını doğrula
    validation_summary = validate_split_integrity(
        source_id=id_records,
        source_ood=ood_records,
        dev_cal=dev_cal_1,
        dev_val=dev_val_1,
    )

    cal_sha256 = bytes_sha256(cal_bytes_1)
    val_sha256 = bytes_sha256(val_bytes_1)

    # Salt okunur determinizm doğrulama kipi (--verify-existing)
    if args.verify_existing:
        disk_cal_bytes = DEV_CAL_CSV.read_bytes()
        disk_val_bytes = DEV_VAL_CSV.read_bytes()
        if disk_cal_bytes != cal_bytes_1:
            raise AssertionError("Diskteki dev_cal.csv yeniden üretilen planla eşleşmiyor!")
        if disk_val_bytes != val_bytes_1:
            raise AssertionError("Diskteki dev_val.csv yeniden üretilen planla eşleşmiyor!")

        post_source_hashes = {
            "clean_eval_25_csv": file_sha256(ID_EVAL_CSV),
            "ood_eval_25_csv": file_sha256(OOD_EVAL_CSV),
        }
        if pre_source_hashes != post_source_hashes:
            raise AssertionError("Kaynak CSV dosyalarının SHA-256 değerleri değişti!")

        print("DETERMİNİZM VE BÜTÜNLÜK DOĞRULAMASI BAŞARILI (--verify-existing)")
        print(f"  dev_cal.csv ({len(dev_cal_1)} kayıt) SHA-256 : {cal_sha256}")
        print(f"  dev_val.csv ({len(dev_val_1)} kayıt) SHA-256 : {val_sha256}")
        print(f"  clean_eval_25.csv SHA-256 (değişmedi)     : {post_source_hashes['clean_eval_25_csv']}")
        print(f"  ood_eval_25.csv   SHA-256 (değişmedi)     : {post_source_hashes['ood_eval_25_csv']}")
        return 0

    # 5. CSV dosyalarını özel oluşturma ('xb') kipiyle diske yaz ve geri okuyarak doğrula
    write_exclusive_bytes(DEV_CAL_CSV, cal_bytes_1)
    write_exclusive_bytes(DEV_VAL_CSV, val_bytes_1)

    if file_sha256(DEV_CAL_CSV) != cal_sha256 or file_sha256(DEV_VAL_CSV) != val_sha256:
        raise AssertionError("Diske yazılan CSV dosyalarının geri-okuma SHA-256 kontrolü başarısız!")

    # 6. İşlem sonrası kaynak dosya SHA-256 kontrolü
    post_source_hashes = {
        "clean_eval_25_csv": file_sha256(ID_EVAL_CSV),
        "ood_eval_25_csv": file_sha256(OOD_EVAL_CSV),
    }
    if pre_source_hashes != post_source_hashes:
        raise AssertionError("Kaynak CSV dosyalarının işlem öncesi/sonrası SHA-256 değerleri uyuşmuyor!")

    validation_summary["integrity_checks"]["deterministic_reproducibility_in_memory"] = True
    validation_summary["integrity_checks"]["source_csv_sha256_unchanged"] = True

    report_payload = {
        "substage": "4A.1",
        "title": "NutriAI Hibrit Kalibrasyon (dev_cal) ve Doğrulama (dev_val) Veri Bölme Raporu",
        "methodology_notice": (
            "clean_eval_25.csv daha önce MobileNetV3-Small erken durdurma / model seçiminde, "
            "ood_eval_25.csv ise önceki OOD keşif analizlerinde kullanılmıştır. Bu nedenle "
            "dev_cal ve dev_val YALNIZCA geliştirme aşaması kalibrasyon ve doğrulama kümeleridir; "
            "bağımsız nihai test kümesi olarak adlandırılamaz. Nihai bağımsız test değerlendirmesi "
            "dokunulmamış 'test' bölümü üzerinde Aşama 5'e bırakılmıştır."
        ),
        "near_duplicate_limitation_notice": (
            "Görsel kesişim denetimleri RGB-PNG normalizasyonlu piksel düzeyinde SHA-256 özetlerine "
            "dayanmaktadır. Piksel düzeyinde SHA-256 yalnızca birebir aynı piksel matrisine sahip "
            "kopyaları kesin olarak yakalar; farklı JPEG sıkıştırma kalitesi, kırpma, yeniden "
            "boyutlandırma veya aynı tabağın farklı açıdan çekilmiş yakın-kopyalarını (near-duplicates) "
            "tamamen tespit edemez."
        ),
        "source_verification": {
            "clean_eval_25": id_meta,
            "ood_eval_25": ood_meta,
            "train_25_disjointness": train_disjoint_meta,
            "raw_original_index_overlap_between_id_and_ood": raw_index_overlap_count,
            "source_file_sha256_before": pre_source_hashes,
            "source_file_sha256_after": post_source_hashes,
            "source_files_unchanged": pre_source_hashes == post_source_hashes,
        },
        "split_policy": {
            **alloc_meta_1,
            "target_counts": {
                "dev_cal": {"id": TARGET_CAL_ID, "ood": TARGET_CAL_OOD, "total": TARGET_CAL_ID + TARGET_CAL_OOD},
                "dev_val": {"id": TARGET_VAL_ID, "ood": TARGET_VAL_OOD, "total": TARGET_VAL_ID + TARGET_VAL_OOD},
            },
            "deviation_from_target": False,
        },
        "output_schema": {
            "columns": OUTPUT_CSV_COLUMNS,
            "files": {
                "dev_cal_csv": {
                    "path": "ml/data/hybrid_calibration/dev_cal.csv",
                    "sha256": cal_sha256,
                    "row_count": len(dev_cal_1),
                },
                "dev_val_csv": {
                    "path": "ml/data/hybrid_calibration/dev_val.csv",
                    "sha256": val_sha256,
                    "row_count": len(dev_val_1),
                },
            },
        },
        **validation_summary,
    }

    report_bytes = (json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_exclusive_bytes(SPLIT_REPORT_JSON, report_bytes)

    print("ALT AŞAMA 4A.1 VERİ BÖLME İŞLEMİ BAŞARIYLA TAMAMLANDI")
    print(f"  dev_cal.csv : {len(dev_cal_1)} kayıt (ID={TARGET_CAL_ID}, OOD={TARGET_CAL_OOD}) | SHA-256={cal_sha256}")
    print(f"  dev_val.csv : {len(dev_val_1)} kayıt (ID={TARGET_VAL_ID}, OOD={TARGET_VAL_OOD}) | SHA-256={val_sha256}")
    print(f"  Rapor JSON  : {SPLIT_REPORT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
