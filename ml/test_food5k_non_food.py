#!/usr/bin/env python3
"""
NutriAI — Alt Aşama 4A.2: Food-5K + Wikimedia Karma Non-Food Çevrimdışı Sentetik Test Paketi
============================================================================================
Gerçek Food-5K veri setini indirmeden, yalnızca `tempfile.TemporaryDirectory` içinde üretilen
sentetik ZIP arşivleri kullanarak tüm güvenlik, metodoloji, deterministik seçim, yedek kuyruğu,
atomik geri alma (rollback) ve galeri geriye dönük uyumluluk gereksinimlerini doğrular.
"""

from __future__ import annotations

import ast
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
from PIL import Image

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from build_non_food_audit_gallery import (
    build_html_document,
    load_staging_candidates,
)
from prepare_food5k_non_food import (
    DECISION_CSV_REQUIRED_COLUMNS,
    DecisionConflictError,
    DecisionValidationError,
    FINAL_FOOD5K_CSV_COLUMNS,
    FinalizationGateError,
    WIKIMEDIA_STAGING_CSV,
    WIKIMEDIA_STRESS_CSV_COLUMNS,
    ZipSecurityError,
    build_deterministic_split_permutation,
    download_food5k_zip_from_official_ftp,
    file_sha256,
    finalize_verified_non_food_indexes,
    load_wikimedia_hashes_and_perceptual,
    read_zip_member_bounded,
    stage_or_replenish_from_zip,
    validate_food5k_jpeg_with_backend,
)
from prepare_non_food_dataset import (
    CLEAN_EVAL_25_CSV,
    DEV_CAL_CSV,
    DEV_VAL_CSV,
    OOD_EVAL_25_CSV,
)


def make_synthetic_jpeg_bytes(
    seed_id: int,
    *,
    width: int = 320,
    height: int = 256,
    quality: int = 90,
) -> bytes:
    """Deterministik, yüksek entropili (gerçekçi sıkıştırma oranlı) sentetik RGB JPEG üretir."""
    rng = np.random.default_rng(seed_id + 10_000)
    base_x = np.linspace(0, 255, width, dtype=np.float32)
    base_y = np.linspace(0, 255, height, dtype=np.float32)[:, None]
    r = ((base_x * ((seed_id % 7) + 1) + base_y * ((seed_id % 5) + 1)) % 256).astype(np.uint8)
    g = ((base_x * ((seed_id % 11) + 2) - base_y * ((seed_id % 3) + 1)) % 256).astype(np.uint8)
    b = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    img.close()
    return buf.getvalue()


def make_near_duplicate_jpeg_bytes(raw_jpeg_bytes: bytes) -> bytes:
    """Farklı SHA-256 ama çok yakın pHash/dHash üreten hafif parlaklık kaydırmalı kopya üretir."""
    with Image.open(io.BytesIO(raw_jpeg_bytes)) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.int16)
    tweaked = np.clip(arr + 2, 0, 255).astype(np.uint8)
    tweaked[0, 0] = [255 - int(tweaked[0, 0, 0]), int(tweaked[0, 0, 1]), int(tweaked[0, 0, 2])]
    out_img = Image.fromarray(tweaked, mode="RGB")
    buf = io.BytesIO()
    out_img.save(buf, format="JPEG", quality=89)
    out_img.close()
    return buf.getvalue()


def build_synthetic_food5k_zip(
    zip_path: Path,
    *,
    train_non_food_count: int = 35,
    val_non_food_count: int = 35,
    eval_non_food_count: int = 8,
    food_per_split: int = 4,
    prefix: str = "Food-5K/",
    override_members: dict[str, bytes] | None = None,
    include_macos_cruft: bool = True,
) -> dict[str, bytes]:
    """Geçici dizinde gerçek Food-5K dizin yapısını taklit eden sentetik ZIP arşivi oluşturur."""
    overrides = override_members or {}
    written_payloads: dict[str, bytes] = {}

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        if include_macos_cruft:
            zf.writestr("__MACOSX/Food-5K/._0_0.jpg", b"macos_resource_fork_stub")
            zf.writestr(f"{prefix}.DS_Store", b"ds_store_stub")
            zf.writestr(f"{prefix}README.txt", b"Synthetic Food-5K test archive\n")

        split_specs = [
            ("training", train_non_food_count, 1000),
            ("validation", val_non_food_count, 5000),
            ("evaluation", eval_non_food_count, 9000),
        ]
        for sp_name, nf_count, base_seed in split_specs:
            for idx in range(nf_count):
                rel_key = f"{sp_name}/0_{idx}.jpg"
                member_name = f"{prefix}{rel_key}"
                payload = overrides.get(rel_key)
                if payload is None:
                    payload = make_synthetic_jpeg_bytes(base_seed + idx)
                zf.writestr(member_name, payload)
                written_payloads[rel_key] = payload

            for f_idx in range(food_per_split):
                food_key = f"{sp_name}/1_{f_idx}.jpg"
                member_name = f"{prefix}{food_key}"
                payload = make_synthetic_jpeg_bytes(base_seed + 500 + f_idx)
                zf.writestr(member_name, payload)
                written_payloads[food_key] = payload

    return written_payloads


def build_synthetic_kaggle_food5k_zip(
    zip_path: Path,
    *,
    train_non_food_count: int = 35,
    val_non_food_count: int = 35,
    eval_non_food_count: int = 8,
    food_per_split: int = 4,
    prefix: str = "",
    img_width: int = 320,
    img_height: int = 256,
) -> dict[str, bytes]:
    """Geçici dizinde Kaggle Food-5K (`<split>/{non_food,food}/<ID>.jpg`) yapısını taklit eden ZIP üretir."""
    written_payloads: dict[str, bytes] = {}
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        split_specs = [
            ("training", train_non_food_count, 1000),
            ("validation", val_non_food_count, 5000),
            ("evaluation", eval_non_food_count, 9000),
        ]
        for sp_name, nf_count, base_seed in split_specs:
            for idx in range(nf_count):
                member_name = f"{prefix}{sp_name}/non_food/{idx}.jpg"
                payload = make_synthetic_jpeg_bytes(
                    base_seed + idx, width=img_width, height=img_height
                )
                zf.writestr(member_name, payload)
                written_payloads[member_name] = payload

            for f_idx in range(food_per_split):
                member_name = f"{prefix}{sp_name}/food/{f_idx}.jpg"
                payload = make_synthetic_jpeg_bytes(
                    base_seed + 500 + f_idx, width=img_width, height=img_height
                )
                zf.writestr(member_name, payload)
                written_payloads[member_name] = payload

    return written_payloads


def write_decisions_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with open(path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DECISION_CSV_REQUIRED_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


class TestFood5KNonFoodOffline(unittest.TestCase):
    """Alt Aşama 4A.2 zorunlu çevrimdışı sentetik test senaryoları (1–12)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._protected_baseline = {
            "non_food_staging": file_sha256(WIKIMEDIA_STAGING_CSV),
            "dev_cal": file_sha256(DEV_CAL_CSV),
            "dev_val": file_sha256(DEV_VAL_CSV),
            "clean_eval_25": file_sha256(CLEAN_EVAL_25_CSV),
            "ood_eval_25": file_sha256(OOD_EVAL_25_CSV),
        }

    @classmethod
    def tearDownClass(cls) -> None:
        after = {
            "non_food_staging": file_sha256(WIKIMEDIA_STAGING_CSV),
            "dev_cal": file_sha256(DEV_CAL_CSV),
            "dev_val": file_sha256(DEV_VAL_CSV),
            "clean_eval_25": file_sha256(CLEAN_EVAL_25_CSV),
            "ood_eval_25": file_sha256(OOD_EVAL_25_CSV),
        }
        if after != cls._protected_baseline:
            raise AssertionError(
                f"Korunan gerçek veri dosyalarından biri test sırasında değişti! {after}"
            )

    def test_01_deterministic_seed42_selection_and_untouched_20_reserves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            t1, t2 = Path(tmp1), Path(tmp2)
            zip1 = t1 / "Food-5K.zip"
            zip2 = t2 / "Food-5K.zip"
            build_synthetic_food5k_zip(zip1, train_non_food_count=35, val_non_food_count=35)
            build_synthetic_food5k_zip(zip2, train_non_food_count=35, val_non_food_count=35)

            empty_wm = t1 / "empty_wm.csv"
            rep1 = stage_or_replenish_from_zip(
                zip_path=zip1,
                staging_csv=t1 / "staging.csv",
                images_parent_dir=t1 / "data",
                report_json=t1 / "report.json",
                target_cal=10,
                target_val=10,
                initial_reserve_count=20,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=empty_wm,
            )
            rep2 = stage_or_replenish_from_zip(
                zip_path=zip2,
                staging_csv=t2 / "staging.csv",
                images_parent_dir=t2 / "data",
                report_json=t2 / "report.json",
                target_cal=10,
                target_val=10,
                initial_reserve_count=20,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=empty_wm,
            )

            self.assertEqual(
                file_sha256(t1 / "staging.csv"),
                file_sha256(t2 / "staging.csv"),
                "Aynı seed=42 ile iki çalıştırma birebir aynı staging CSV üretmelidir.",
            )
            self.assertEqual(
                rep1["untouched_reserve_queue_preview_20_per_split"],
                rep2["untouched_reserve_queue_preview_20_per_split"],
            )
            for sp in ("training", "validation"):
                reserves = rep1["untouched_reserve_queue_preview_20_per_split"][sp]
                self.assertEqual(len(reserves), 20)
                for res_orig_id in reserves:
                    res_disk_path = t1 / "data" / "food5k_non_food" / res_orig_id
                    self.assertFalse(
                        res_disk_path.exists(),
                        f"Yedek aday başlangıçta diske çıkarılmamalıdır: {res_disk_path}",
                    )

            with open(t1 / "staging.csv", mode="r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 20)
            self.assertTrue(all(r["review_status"] == "pending_review" for r in rows))
            self.assertTrue(all(r["calibration_split"] == "" for r in rows))

    def test_02_training_validation_split_isolation_and_class1_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            zpath = tp / "Food-5K.zip"
            build_synthetic_food5k_zip(zpath, train_non_food_count=28, val_non_food_count=28, food_per_split=6)

            stage_or_replenish_from_zip(
                zip_path=zpath,
                staging_csv=tp / "staging.csv",
                images_parent_dir=tp / "data",
                report_json=tp / "report.json",
                target_cal=7,
                target_val=8,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=tp / "none.csv",
            )

            with open(tp / "staging.csv", mode="r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))

            cal_rows = [r for r in rows if r["record_id"].startswith("f5k_cal_")]
            val_rows = [r for r in rows if r["record_id"].startswith("f5k_val_")]
            self.assertEqual(len(cal_rows), 7)
            self.assertEqual(len(val_rows), 8)

            for r in cal_rows:
                self.assertEqual(r["source_split"], "training")
                self.assertTrue(r["original_id"].startswith("training/0_"))
                self.assertEqual(r["scene_group_key"], "food5k:dev_cal")
            for r in val_rows:
                self.assertEqual(r["source_split"], "validation")
                self.assertTrue(r["original_id"].startswith("validation/0_"))
                self.assertEqual(r["scene_group_key"], "food5k:dev_val")

            extracted_files = list((tp / "data" / "food5k_non_food").rglob("*.jpg"))
            self.assertEqual(len(extracted_files), 15)
            for ef in extracted_files:
                self.assertTrue(ef.name.startswith("0_"), f"ClassID=1 yemek görseli çıkarıldı: {ef}")

    def test_03_evaluation_split_content_strictly_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            zpath = tp / "Food-5K.zip"
            build_synthetic_food5k_zip(
                zpath,
                train_non_food_count=25,
                val_non_food_count=25,
                eval_non_food_count=12,
                food_per_split=5,
            )

            opened_members: list[str] = []
            orig_open = zipfile.ZipFile.open

            def spy_zip_open(self_zf: zipfile.ZipFile, name: Any, *args: Any, **kwargs: Any) -> Any:
                member_name = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
                opened_members.append(member_name)
                if "evaluation" in member_name.lower():
                    raise AssertionError(f"YASAK İHLALİ: evaluation üyesi açıldı: {member_name}")
                return orig_open(self_zf, name, *args, **kwargs)

            with mock.patch.object(zipfile.ZipFile, "open", new=spy_zip_open):
                rep = stage_or_replenish_from_zip(
                    zip_path=zpath,
                    staging_csv=tp / "staging.csv",
                    images_parent_dir=tp / "data",
                    report_json=tp / "report.json",
                    target_cal=5,
                    target_val=5,
                    known_10252_override=set(),
                    ood_perceptual_override=[],
                    wikimedia_staging_csv=tp / "none.csv",
                )

            self.assertEqual(len(opened_members), 10)
            self.assertTrue(all("evaluation" not in m.lower() for m in opened_members))
            self.assertEqual(
                rep["zip_inspection"]["header_counts_by_split_and_class"]["evaluation"],
                {"0": 12, "1": 5},
            )
            self.assertEqual(rep["zip_inspection"]["evaluation_members_opened_or_hashed"], 0)
            self.assertFalse((tp / "data" / "food5k_non_food" / "evaluation").exists())

            with zipfile.ZipFile(zpath, mode="r") as zf:
                with self.assertRaises(RuntimeError):
                    read_zip_member_bounded(zf, "Food-5K/evaluation/0_0.jpg", 4096)
                with self.assertRaises(RuntimeError):
                    read_zip_member_bounded(zf, "evaluation/0_0.jpg", 4096)

    def test_04_backend_validation_rejects_corrupt_nonjpeg_lowres_and_pixel_bomb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            zpath = tp / "Food-5K.zip"

            # PNG baytları ama .jpg uzantılı
            png_buf = io.BytesIO()
            Image.new("RGB", (256, 256), color=(20, 40, 60)).save(png_buf, format="PNG")

            # <128 px düşük çözünürlüklü JPEG
            tiny_jpeg = make_synthetic_jpeg_bytes(777, width=96, height=96)

            # >25 MP (5100 x 5100 = 26.01 MP) piksel bombası JPEG (ancak <10 MB dosya boyutu)
            bomb_buf = io.BytesIO()
            bomb_img = Image.new("RGB", (5100, 5100), color=(120, 80, 40))
            # Aşırı sıkıştırma (zip bomb) eşiğine takılmadan >25 MP sınırını test etmek için gürültü ekle
            rng = np.random.default_rng(999)
            noise_tile = rng.integers(0, 256, size=(510, 510, 3), dtype=np.uint8)
            full_arr = np.tile(noise_tile, (10, 10, 1))
            bomb_img.close()
            bomb_img = Image.fromarray(full_arr, mode="RGB")
            bomb_img.save(bomb_buf, format="JPEG", quality=35)
            bomb_img.close()
            bomb_bytes = bomb_buf.getvalue()
            self.assertLess(len(bomb_bytes), 10 * 1024 * 1024)

            with self.assertRaises(ValueError):
                validate_food5k_jpeg_with_backend(bomb_bytes)

            overrides = {
                "training/0_0.jpg": b"\xff\xd8\xff\xe0corrupt_truncated_jpeg_stream",
                "training/0_1.jpg": png_buf.getvalue(),
                "training/0_2.jpg": tiny_jpeg,
                "training/0_3.jpg": bomb_bytes,
            }
            build_synthetic_food5k_zip(
                zpath,
                train_non_food_count=10,
                val_non_food_count=8,
                override_members=overrides,
            )

            rep = stage_or_replenish_from_zip(
                zip_path=zpath,
                staging_csv=tp / "staging.csv",
                images_parent_dir=tp / "data",
                report_json=tp / "report.json",
                target_cal=6,
                target_val=4,
                initial_reserve_count=2,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=tp / "none.csv",
            )

            rej = rep["rejection_summary_this_run"]
            self.assertGreaterEqual(rej.get("backend_validation_rejected", 0), 3)
            self.assertEqual(rej.get("resolution_too_low", 0), 1)
            self.assertEqual(rep["staging_counts"]["total_staged"], 10)

    def test_05_exact_sha256_and_perceptual_phash_dhash_deduplication(self) -> None:
        # Gerçek Wikimedia CSV'nin salt okunur yüklendiğini de doğrula
        real_wm_hashes, real_wm_perc, real_wm_49 = load_wikimedia_hashes_and_perceptual()
        self.assertEqual(len(real_wm_perc), 84)
        self.assertEqual(len(real_wm_49), 49)
        self.assertGreaterEqual(len(real_wm_hashes), 84)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            zpath = tp / "Food-5K.zip"

            dup_known_bytes = make_synthetic_jpeg_bytes(4001)
            dup_known_sha = hashlib.sha256(dup_known_bytes).hexdigest()

            cross_exact_bytes = make_synthetic_jpeg_bytes(4002)
            base_near_bytes = make_synthetic_jpeg_bytes(4003)
            val_near_bytes = make_near_duplicate_jpeg_bytes(base_near_bytes)
            self.assertNotEqual(
                hashlib.sha256(base_near_bytes).hexdigest(),
                hashlib.sha256(val_near_bytes).hexdigest(),
            )

            ood_ref_info = validate_food5k_jpeg_with_backend(make_near_duplicate_jpeg_bytes(base_near_bytes))

            # Permütasyon sırasındaki ilk adayları bul ki hem bilinen SHA-256 hem bölümler arası
            # tam kopya çakışmasının kesinlikle ziyaret edilip elendiği doğrulansın
            tr_dummy = [
                {"image_num": i, "norm_path": f"Food-5K/training/0_{i}.jpg", "short_name": f"0_{i}.jpg"}
                for i in range(6)
            ]
            va_dummy = [
                {"image_num": i, "norm_path": f"Food-5K/validation/0_{i}.jpg", "short_name": f"0_{i}.jpg"}
                for i in range(6)
            ]
            tr_perm = build_deterministic_split_permutation(tr_dummy, source_split="training")
            va_perm = build_deterministic_split_permutation(va_dummy, source_split="validation")

            overrides = {
                f"training/{tr_perm[0]['short_name']}": dup_known_bytes,     # 10.252 SHA-256 çakışması -> elenmeli
                f"training/{tr_perm[1]['short_name']}": cross_exact_bytes,   # training'e alınır
                f"training/{tr_perm[2]['short_name']}": base_near_bytes,     # pHash yakın kopya tabanı
                f"validation/{va_perm[0]['short_name']}": cross_exact_bytes, # training ile aynı SHA-256 -> elenmeli!
                f"validation/{va_perm[1]['short_name']}": val_near_bytes,    # training ile yakın kopya -> uyarılanmalı!
            }
            build_synthetic_food5k_zip(
                zpath,
                train_non_food_count=6,
                val_non_food_count=6,
                override_members=overrides,
            )

            rep = stage_or_replenish_from_zip(
                zip_path=zpath,
                staging_csv=tp / "staging.csv",
                images_parent_dir=tp / "data",
                report_json=tp / "report.json",
                target_cal=5,
                target_val=5,
                known_10252_override={dup_known_sha},
                ood_perceptual_override=[
                    {
                        "ref_id": "ood_eval_25:synthetic_01",
                        "phash_64": ood_ref_info["phash_64"],
                        "dhash_64": ood_ref_info["dhash_64"],
                    }
                ],
                wikimedia_staging_csv=tp / "none.csv",
            )

            self.assertEqual(rep["rejection_summary_this_run"].get("exact_sha256_collision"), 2)
            pairs = rep["hash_and_near_duplicate_scope"]["suspicious_near_duplicate_pairs"]
            pair_types = {p["pair_type"] for p in pairs}
            self.assertIn("food5k_cal_vs_val", pair_types)
            self.assertIn("food5k_vs_existing_pool", pair_types)

            with open(tp / "staging.csv", mode="r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            cal_shas = {r["rgb_sha256"] for r in rows if r["source_split"] == "training"}
            val_shas = {r["rgb_sha256"] for r in rows if r["source_split"] == "validation"}
            self.assertEqual(len(cal_shas & val_shas), 0)
            self.assertNotIn(dup_known_sha, cal_shas | val_shas)

    def test_06_zip_security_rejects_unsafe_archives_and_no_extractall(self) -> None:
        # 1) AST üzerinde extractall çağrısı bulunmadığını doğrula
        src_text = (ML_DIR / "prepare_food5k_non_food.py").read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "extractall":
                self.fail("prepare_food5k_non_food.py içinde yasaklı extractall çağrısı tespit edildi!")

        valid_jpg = make_synthetic_jpeg_bytes(501)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)

            def _assert_zip_rejected(name: str, builder_fn: Any) -> None:
                zp = tp / f"{name}.zip"
                builder_fn(zp)
                with self.assertRaises(ZipSecurityError, msg=f"Güvensiz ZIP reddedilmeliydi: {name}"):
                    stage_or_replenish_from_zip(
                        zip_path=zp,
                        staging_csv=tp / f"{name}_staging.csv",
                        images_parent_dir=tp / f"{name}_data",
                        report_json=tp / f"{name}_rep.json",
                        target_cal=1,
                        target_val=1,
                        known_10252_override=set(),
                        ood_perceptual_override=[],
                        wikimedia_staging_csv=tp / "none.csv",
                    )

            # a) Path traversal (..)
            def _make_traversal(zp: Path) -> None:
                with zipfile.ZipFile(zp, "w") as zf:
                    zf.writestr("training/../../evil.jpg", valid_jpg)
                    zf.writestr("validation/0_0.jpg", valid_jpg)

            _assert_zip_rejected("traversal", _make_traversal)

            # b) Mutlak yol (/...)
            def _make_abs(zp: Path) -> None:
                with zipfile.ZipFile(zp, "w") as zf:
                    zf.writestr("/training/0_0.jpg", valid_jpg)
                    zf.writestr("validation/0_0.jpg", valid_jpg)

            _assert_zip_rejected("abspath", _make_abs)

            # c) Windows sürücü harfi / ters eğik çizgi
            def _make_win_drive(zp: Path) -> None:
                with zipfile.ZipFile(zp, "w") as zf:
                    zf.writestr("C:\\training\\0_0.jpg", valid_jpg)
                    zf.writestr("validation/0_0.jpg", valid_jpg)

            _assert_zip_rejected("windrive", _make_win_drive)

            # d) Mükerrer üye yolu
            def _make_duplicate(zp: Path) -> None:
                with zipfile.ZipFile(zp, "w") as zf:
                    zf.writestr("training/0_0.jpg", valid_jpg)
                    zf.writestr("training/./0_0.jpg", valid_jpg)
                    zf.writestr("validation/0_0.jpg", valid_jpg)

            _assert_zip_rejected("duplicate_member", _make_duplicate)

            # e) Beklenmeyen dosya uzantısı / tipi
            def _make_unexpected_ext(zp: Path) -> None:
                with zipfile.ZipFile(zp, "w") as zf:
                    zf.writestr("training/0_0.jpg", valid_jpg)
                    zf.writestr("validation/0_0.jpg", valid_jpg)
                    zf.writestr("training/autorun.py", b"print('bad')\n")

            _assert_zip_rejected("unexpected_ext", _make_unexpected_ext)

            # f) Sembolik bağ (Unix symlink mode 0o120777)
            def _make_symlink(zp: Path) -> None:
                with zipfile.ZipFile(zp, "w") as zf:
                    sym = zipfile.ZipInfo("training/0_0.jpg")
                    sym.external_attr = 0o120777 << 16
                    zf.writestr(sym, b"/etc/passwd")
                    zf.writestr("validation/0_0.jpg", valid_jpg)

            _assert_zip_rejected("symlink", _make_symlink)

            # g) Aşırı sıkıştırma oranı (zip bomb >50x, >64 KB)
            def _make_zip_bomb_ratio(zp: Path) -> None:
                with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    zf.writestr("training/0_0.jpg", b"\x00" * 400_000)
                    zf.writestr("validation/0_0.jpg", valid_jpg)

            _assert_zip_rejected("zip_bomb_ratio", _make_zip_bomb_ratio)

            # h) Akış boyutu beyan edilen boyutu aşarsa sınırlandırılmış okuyucu reddetmeli
            good_zp = tp / "good_single.zip"
            build_synthetic_food5k_zip(good_zp, train_non_food_count=2, val_non_food_count=2)
            with zipfile.ZipFile(good_zp, "r") as zf:
                with self.assertRaises(ZipSecurityError):
                    read_zip_member_bounded(zf, "Food-5K/training/0_0.jpg", declared_size=10)

    def test_07_disk_budget_1gb_enforcement_and_ftp_missing_env_no_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            zpath = tp / "Food-5K.zip"
            build_synthetic_food5k_zip(zpath, train_non_food_count=10, val_non_food_count=10)

            # Çok dar bir bütçe sınırı vererek 1 GB bütçe korumasının tetiklendiğini doğrula
            with self.assertRaises(RuntimeError) as ctx:
                stage_or_replenish_from_zip(
                    zip_path=zpath,
                    staging_csv=tp / "staging.csv",
                    images_parent_dir=tp / "data",
                    report_json=tp / "report.json",
                    target_cal=5,
                    target_val=5,
                    budget_limit=1024,  # 1 KB yapay bütçe -> anında reddedilmeli
                    known_10252_override=set(),
                    ood_perceptual_override=[],
                    wikimedia_staging_csv=tp / "none.csv",
                )
            self.assertIn("disk bütçesi aşıldı", str(ctx.exception))

            # FTP ortam değişkenleri yokken indirme denemesi alternatif kaynağa geçmeden hata vermeli
            missing_zip = tp / "nonexistent_Food-5K.zip"
            clean_env = {
                k: v for k, v in os.environ.items() if not k.startswith("FOOD5K_FTP_")
            }
            with mock.patch.dict(os.environ, clean_env, clear=True):
                with self.assertRaises(RuntimeError) as ftp_ctx:
                    download_food5k_zip_from_official_ftp(missing_zip)
                self.assertIn("FOOD5K_FTP_HOST", str(ftp_ctx.exception))
            self.assertFalse(missing_zip.exists())

            # FTP hata durumunda parola ve kullanıcı adının hata mesajında maskelendiğini doğrula
            fake_env = {
                "FOOD5K_FTP_HOST": "127.0.0.1",
                "FOOD5K_FTP_USER": "dummy_test_user_xyz",
                "FOOD5K_FTP_PASSWORD": "dummy_test_secret_pw_987",
            }
            with mock.patch.dict(os.environ, fake_env, clear=False):
                with mock.patch("prepare_food5k_non_food.ftplib.FTP") as mock_ftp_cls:
                    inst = mock_ftp_cls.return_value.__enter__.return_value
                    inst.connect.side_effect = OSError(
                        "Auth failed for dummy_test_user_xyz with dummy_test_secret_pw_987"
                    )
                    with self.assertRaises(RuntimeError) as sec_ctx:
                        download_food5k_zip_from_official_ftp(missing_zip, budget_limit=2_000_000_000)
                    err_text = str(sec_ctx.exception)
                    self.assertNotIn("dummy_test_user_xyz", err_text)
                    self.assertNotIn("dummy_test_secret_pw_987", err_text)
                    self.assertIn("<redacted>", err_text)
                    self.assertIn("alternatif kaynaktan otomatik indirme yapılmamıştır", err_text)

    def test_08_reserve_replenishment_within_20_and_beyond_20_exhaustion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            zpath = tp / "Food-5K.zip"
            build_synthetic_food5k_zip(zpath, train_non_food_count=40, val_non_food_count=15)
            staging_csv = tp / "staging.csv"
            data_dir = tp / "data"
            rep_json = tp / "report.json"

            # Başlangıç: 5 cal + 5 val (training'de 20 yedek aday sırada bekliyor)
            rep0 = stage_or_replenish_from_zip(
                zip_path=zpath,
                staging_csv=staging_csv,
                images_parent_dir=data_dir,
                report_json=rep_json,
                target_cal=5,
                target_val=5,
                initial_reserve_count=20,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=tp / "none.csv",
            )
            initial_train_reserves = list(rep0["untouched_reserve_queue_preview_20_per_split"]["training"])
            self.assertEqual(len(initial_train_reserves), 20)

            with open(staging_csv, mode="r", encoding="utf-8", newline="") as f:
                rows0 = list(csv.DictReader(f))

            # Tur 1 (<=20 yedek kullanımı): training'den 1 rejected + 1 uncertain_review -> tam 2 yedek çekilmeli
            decs1: list[dict[str, str]] = []
            cal_seen = 0
            for r in rows0:
                st = "approved"
                rsn = ""
                if r["source_split"] == "training":
                    cal_seen += 1
                    if cal_seen == 1:
                        st, rsn = "rejected", "gercek_yiyecek_icecek_var"
                    elif cal_seen == 2:
                        st, rsn = "uncertain_review", "yuz_mahremiyet_uygunsuz"
                decs1.append(
                    {
                        "record_id": r["record_id"],
                        "category": r["category"],
                        "subcategory": r["subcategory"],
                        "review_status": st,
                        "review_reason": rsn,
                        "reviewer_note": "tur1",
                        "rgb_sha256": r["rgb_sha256"],
                        "updated_at": "2026-12-02T12:00:00Z",
                    }
                )
            dec1_csv = tp / "dec1.csv"
            write_decisions_csv(dec1_csv, decs1)

            rep1 = stage_or_replenish_from_zip(
                zip_path=zpath,
                staging_csv=staging_csv,
                images_parent_dir=data_dir,
                report_json=rep_json,
                target_cal=5,
                target_val=5,
                initial_reserve_count=20,
                decisions_csv=dec1_csv,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=tp / "none.csv",
            )
            self.assertEqual(rep1["staging_counts"]["newly_extracted_this_run"], 2)

            with open(staging_csv, mode="r", encoding="utf-8", newline="") as f:
                rows1 = list(csv.DictReader(f))
            new_rows1 = [r for r in rows1 if r["record_id"] in ("f5k_cal_0006", "f5k_cal_0007")]
            self.assertEqual([r["original_id"] for r in new_rows1], initial_train_reserves[:2])
            self.assertTrue(all(r["review_status"] == "pending_review" for r in new_rows1))

            # Tur 2 (>20 yedek tükenmesi): art arda 22 ek reddetme ile toplam 24 yedek (>20) çekildiğini doğrula
            rejected_total = 2  # Tur 1'deki 1 rejected + 1 uncertain_review
            round_idx = 2
            while rejected_total < 24:
                with open(staging_csv, mode="r", encoding="utf-8", newline="") as f:
                    cur_rows = list(csv.DictReader(f))
                pend_train = [
                    r for r in cur_rows
                    if r["source_split"] == "training" and r["review_status"] == "pending_review"
                ]
                # Ayrıca gerekirse henüz reddedilmemiş birkaç training kaydını yeni zaman damgasıyla reddet
                batch_decs: list[dict[str, str]] = []
                for r in cur_rows:
                    st = r["review_status"]
                    rsn = r["review_reason"]
                    upd = r["reviewed_at_utc"] or f"2026-12-02T12:{round_idx:02d}:00Z"
                    if r in pend_train and rejected_total < 24:
                        st = "rejected"
                        rsn = "gercek_yiyecek_icecek_var"
                        upd = f"2026-12-02T13:{round_idx:02d}:00Z"
                        rejected_total += 1
                    elif (
                        r["source_split"] == "training"
                        and r["review_status"] == "approved"
                        and rejected_total < 24
                    ):
                        st = "rejected"
                        rsn = "gercek_yiyecek_icecek_var"
                        upd = f"2026-12-02T13:{round_idx:02d}:30Z"
                        rejected_total += 1
                    batch_decs.append(
                        {
                            "record_id": r["record_id"],
                            "category": r["category"],
                            "subcategory": r["subcategory"],
                            "review_status": st,
                            "review_reason": rsn,
                            "reviewer_note": f"tur_{round_idx}",
                            "rgb_sha256": r["rgb_sha256"],
                            "updated_at": upd,
                        }
                    )
                dec_n_csv = tp / f"dec_{round_idx}.csv"
                write_decisions_csv(dec_n_csv, batch_decs)
                stage_or_replenish_from_zip(
                    zip_path=zpath,
                    staging_csv=staging_csv,
                    images_parent_dir=data_dir,
                    report_json=rep_json,
                    target_cal=5,
                    target_val=5,
                    initial_reserve_count=20,
                    decisions_csv=dec_n_csv,
                    allow_decision_override=True,
                    known_10252_override=set(),
                    ood_perceptual_override=[],
                    wikimedia_staging_csv=tp / "none.csv",
                )
                round_idx += 1

            with open(staging_csv, mode="r", encoding="utf-8", newline="") as f:
                final_rows = list(csv.DictReader(f))
            train_rows = [r for r in final_rows if r["source_split"] == "training"]
            # 5 başlangıç + 24 yedek = 29 aday çekildi (>20 başlangıç yedek sınırı kesintisiz aşıldı!)
            self.assertEqual(len(train_rows), 29)
            active_train = [
                r for r in train_rows if r["review_status"] in ("approved", "pending_review")
            ]
            self.assertEqual(len(active_train), 5)

    def test_09_finalization_gate_blocks_unreviewed_and_exports_modular_indexes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            zpath = tp / "Food-5K.zip"
            build_synthetic_food5k_zip(zpath, train_non_food_count=15, val_non_food_count=15)
            staging_csv = tp / "staging.csv"
            data_dir = tp / "data"
            rep_json = tp / "report.json"
            out_cal = tp / "food5k_non_food_dev_cal.csv"
            out_val = tp / "food5k_non_food_dev_val.csv"
            out_wm = tp / "wikimedia_non_food_dev_49.csv"

            stage_or_replenish_from_zip(
                zip_path=zpath,
                staging_csv=staging_csv,
                images_parent_dir=data_dir,
                report_json=rep_json,
                target_cal=4,
                target_val=4,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=WIKIMEDIA_STAGING_CSV,
            )

            # 1) Onay bayrağı olmadan finalize reddedilmeli
            with self.assertRaises(FinalizationGateError):
                finalize_verified_non_food_indexes(
                    confirm_review_completed=False,
                    staging_csv=staging_csv,
                    images_parent_dir=data_dir,
                    out_cal_csv=out_cal,
                    out_val_csv=out_val,
                    out_wikimedia_csv=out_wm,
                    target_cal=4,
                    target_val=4,
                )
            self.assertFalse(out_cal.exists())

            # 2) Onay bayrağı verilse bile pending_review varken reddedilmeli
            with self.assertRaises(FinalizationGateError):
                finalize_verified_non_food_indexes(
                    confirm_review_completed=True,
                    staging_csv=staging_csv,
                    images_parent_dir=data_dir,
                    out_cal_csv=out_cal,
                    out_val_csv=out_val,
                    out_wikimedia_csv=out_wm,
                    target_cal=4,
                    target_val=4,
                )
            self.assertFalse(out_cal.exists())

            # 3) 1 aday reddedilip yedek çekildiğinde yeni yedek hâlâ pending_review iken finalize reddedilmeli
            with open(staging_csv, mode="r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            decs_partial = []
            for idx, r in enumerate(rows):
                st = "rejected" if idx == 0 else "approved"
                decs_partial.append(
                    {
                        "record_id": r["record_id"],
                        "category": r["category"],
                        "subcategory": r["subcategory"],
                        "review_status": st,
                        "review_reason": "gercek_yiyecek_icecek_var" if idx == 0 else "",
                        "reviewer_note": "",
                        "rgb_sha256": r["rgb_sha256"],
                        "updated_at": "2026-12-02T14:00:00Z",
                    }
                )
            dec_part_csv = tp / "dec_part.csv"
            write_decisions_csv(dec_part_csv, decs_partial)
            stage_or_replenish_from_zip(
                zip_path=zpath,
                staging_csv=staging_csv,
                images_parent_dir=data_dir,
                report_json=rep_json,
                target_cal=4,
                target_val=4,
                decisions_csv=dec_part_csv,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=WIKIMEDIA_STAGING_CSV,
            )

            with self.assertRaises(FinalizationGateError):
                finalize_verified_non_food_indexes(
                    confirm_review_completed=True,
                    staging_csv=staging_csv,
                    images_parent_dir=data_dir,
                    out_cal_csv=out_cal,
                    out_val_csv=out_val,
                    out_wikimedia_csv=out_wm,
                    target_cal=4,
                    target_val=4,
                )

            # 4) Yeni çekilen yedek aday da incelenip onaylandıktan sonra finalize başarılı olmalı
            with open(staging_csv, mode="r", encoding="utf-8", newline="") as f:
                rows_after_rep = list(csv.DictReader(f))
            decs_all_done = []
            for r in rows_after_rep:
                st = r["review_status"] if r["review_status"] != "pending_review" else "approved"
                decs_all_done.append(
                    {
                        "record_id": r["record_id"],
                        "category": r["category"],
                        "subcategory": r["subcategory"],
                        "review_status": st,
                        "review_reason": r["review_reason"],
                        "reviewer_note": r["reviewer_note"],
                        "rgb_sha256": r["rgb_sha256"],
                        "updated_at": r["reviewed_at_utc"] or "2026-12-02T14:15:00Z",
                    }
                )
            dec_done_csv = tp / "dec_done.csv"
            write_decisions_csv(dec_done_csv, decs_all_done)
            stage_or_replenish_from_zip(
                zip_path=zpath,
                staging_csv=staging_csv,
                images_parent_dir=data_dir,
                report_json=rep_json,
                target_cal=4,
                target_val=4,
                decisions_csv=dec_done_csv,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=WIKIMEDIA_STAGING_CSV,
            )

            fin_res = finalize_verified_non_food_indexes(
                confirm_review_completed=True,
                staging_csv=staging_csv,
                images_parent_dir=data_dir,
                wikimedia_staging_csv=WIKIMEDIA_STAGING_CSV,
                out_cal_csv=out_cal,
                out_val_csv=out_val,
                out_wikimedia_csv=out_wm,
                target_cal=4,
                target_val=4,
            )
            self.assertEqual(fin_res, {"dev_cal_count": 4, "dev_val_count": 4, "wikimedia_stress_count": 49})

            with open(out_cal, mode="r", encoding="utf-8", newline="") as f:
                cal_reader = csv.DictReader(f)
                self.assertEqual(cal_reader.fieldnames, FINAL_FOOD5K_CSV_COLUMNS)
                cal_final = list(cal_reader)
            with open(out_val, mode="r", encoding="utf-8", newline="") as f:
                val_reader = csv.DictReader(f)
                self.assertEqual(val_reader.fieldnames, FINAL_FOOD5K_CSV_COLUMNS)
                val_final = list(val_reader)
            with open(out_wm, mode="r", encoding="utf-8", newline="") as f:
                wm_reader = csv.DictReader(f)
                self.assertEqual(wm_reader.fieldnames, WIKIMEDIA_STRESS_CSV_COLUMNS)
                wm_final = list(wm_reader)

            self.assertEqual(len(cal_final), 4)
            self.assertEqual(len(val_final), 4)
            self.assertEqual(len(wm_final), 49)
            self.assertTrue(all(r["calibration_split"] == "dev_cal" for r in cal_final))
            self.assertTrue(all(r["calibration_split"] == "dev_val" for r in val_final))
            self.assertTrue(
                all(
                    r["evaluation_role"] == "supplementary_stress_test_only_do_not_calibrate"
                    for r in wm_final
                )
            )

    def test_10_atomic_rollback_preserves_existing_files_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            zpath = tp / "Food-5K.zip"
            build_synthetic_food5k_zip(zpath, train_non_food_count=15, val_non_food_count=15)
            staging_csv = tp / "staging.csv"
            data_dir = tp / "data"
            rep_json = tp / "report.json"

            stage_or_replenish_from_zip(
                zip_path=zpath,
                staging_csv=staging_csv,
                images_parent_dir=data_dir,
                report_json=rep_json,
                target_cal=3,
                target_val=3,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=tp / "none.csv",
            )

            # Önce geçerli bir karar turu uygula ki hem onaylı kararlar hem dosyalar mevcut olsun
            with open(staging_csv, mode="r", encoding="utf-8", newline="") as f:
                base_rows = list(csv.DictReader(f))
            approve_all = [
                {
                    "record_id": r["record_id"],
                    "category": r["category"],
                    "subcategory": r["subcategory"],
                    "review_status": "approved",
                    "review_reason": "",
                    "reviewer_note": "korunmali",
                    "rgb_sha256": r["rgb_sha256"],
                    "updated_at": "2026-12-02T15:00:00Z",
                }
                for r in base_rows
            ]
            ok_dec = tp / "ok_dec.csv"
            write_decisions_csv(ok_dec, approve_all)
            rep_ok = stage_or_replenish_from_zip(
                zip_path=zpath,
                staging_csv=staging_csv,
                images_parent_dir=data_dir,
                report_json=rep_json,
                target_cal=3,
                target_val=3,
                decisions_csv=ok_dec,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=tp / "none.csv",
            )

            snap_staging_sha = file_sha256(staging_csv)
            snap_report_sha = file_sha256(rep_json)
            snap_files = sorted(
                (str(p.relative_to(data_dir)), file_sha256(p))
                for p in (data_dir / "food5k_non_food").rglob("*")
                if p.is_file()
            )
            current_used = rep_ok["disk_usage"]["combined_non_food_bytes"]

            # Hata A: SHA-256 uyuşmazlığı içeren bozuk karar dosyası
            bad_sha_rows = [dict(x) for x in approve_all]
            bad_sha_rows[-1]["rgb_sha256"] = "0" * 64
            bad_dec = tp / "bad_dec.csv"
            write_decisions_csv(bad_dec, bad_sha_rows)
            with self.assertRaises(DecisionValidationError):
                stage_or_replenish_from_zip(
                    zip_path=zpath,
                    staging_csv=staging_csv,
                    images_parent_dir=data_dir,
                    report_json=rep_json,
                    target_cal=3,
                    target_val=3,
                    decisions_csv=bad_dec,
                    known_10252_override=set(),
                    ood_perceptual_override=[],
                    wikimedia_staging_csv=tp / "none.csv",
                )

            # Hata B: Override izni olmadan karar değiştirme girişimi (DecisionConflictError)
            conflict_rows = [dict(x) for x in approve_all]
            conflict_rows[0]["review_status"] = "rejected"
            conflict_rows[0]["updated_at"] = "2026-12-02T16:00:00Z"
            conflict_dec = tp / "conflict_dec.csv"
            write_decisions_csv(conflict_dec, conflict_rows)
            with self.assertRaises(DecisionConflictError):
                stage_or_replenish_from_zip(
                    zip_path=zpath,
                    staging_csv=staging_csv,
                    images_parent_dir=data_dir,
                    report_json=rep_json,
                    target_cal=3,
                    target_val=3,
                    decisions_csv=conflict_dec,
                    allow_decision_override=False,
                    known_10252_override=set(),
                    ood_perceptual_override=[],
                    wikimedia_staging_csv=tp / "none.csv",
                )

            # Hata C: 2 kayıt reddedilip yedek çıkarılırken 1. yedek yazıldıktan sonra 2. yedekte bütçe aşımı!
            reject_two = [dict(x) for x in approve_all]
            reject_two[0]["review_status"] = "rejected"
            reject_two[0]["updated_at"] = "2026-12-02T16:10:00Z"
            reject_two[1]["review_status"] = "rejected"
            reject_two[1]["updated_at"] = "2026-12-02T16:10:00Z"
            rej2_dec = tp / "rej2_dec.csv"
            write_decisions_csv(rej2_dec, reject_two)

            # Yalnızca ~1 ek görsele yetecek bütçe ver -> 2. yedek görselde hata fırlatıp 1.'yi geri almalı!
            sample_jpg_size = (data_dir / base_rows[0]["image_path"]).stat().st_size
            tight_mid_budget = current_used + sample_jpg_size + 5000
            with self.assertRaises(RuntimeError):
                stage_or_replenish_from_zip(
                    zip_path=zpath,
                    staging_csv=staging_csv,
                    images_parent_dir=data_dir,
                    report_json=rep_json,
                    target_cal=3,
                    target_val=3,
                    decisions_csv=rej2_dec,
                    allow_decision_override=True,
                    budget_limit=tight_mid_budget,
                    known_10252_override=set(),
                    ood_perceptual_override=[],
                    wikimedia_staging_csv=tp / "none.csv",
                )

            # Tüm 3 hatadan sonra hem CSV'ler hem klasördeki JPEG'ler bayt-bayt korunmuş olmalı
            self.assertEqual(file_sha256(staging_csv), snap_staging_sha)
            self.assertEqual(file_sha256(rep_json), snap_report_sha)
            after_files = sorted(
                (str(p.relative_to(data_dir)), file_sha256(p))
                for p in (data_dir / "food5k_non_food").rglob("*")
                if p.is_file()
            )
            self.assertEqual(after_files, snap_files)
            leftover_tmps = list(tp.rglob("*.tmp")) + list(tp.rglob("*.part"))
            self.assertEqual(leftover_tmps, [])

    def test_11_gallery_backward_compatibility_wikimedia_and_opt_in_food5k(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)

            # A) Varsayılan 'wikimedia' kipi (gerçek non_food_staging.csv salt okunur okunur)
            wm_cands = load_staging_candidates(
                WIKIMEDIA_STAGING_CSV,
                output_html_dir=tp,
                gallery_mode="wikimedia",
            )
            self.assertEqual(len(wm_cands), 84)
            wm_counts = Counter(c["review_status"] for c in wm_cands)
            self.assertEqual(
                dict(wm_counts),
                {"approved": 49, "rejected": 23, "uncertain_review": 12},
            )
            wm_html = build_html_document(
                wm_cands,
                file_sha256(WIKIMEDIA_STAGING_CSV),
                {},
                gallery_mode="wikimedia",
            )
            self.assertNotIn("food5k-bulk-bar", wm_html)
            self.assertNotIn("btn-bulk-approve-remaining", wm_html)
            self.assertIn("non_food_review_decisions.csv", wm_html)
            self.assertIn("object-fit: contain", wm_html)
            self.assertNotIn("<script src=", wm_html)
            self.assertNotIn("<link ", wm_html)

            # B) Opt-in 'food5k' kipi
            zpath = tp / "Food-5K.zip"
            build_synthetic_food5k_zip(zpath, train_non_food_count=8, val_non_food_count=8)
            f5k_staging = tp / "f5k_staging.csv"
            f5k_data = tp / "data"
            f5k_rep = tp / "f5k_rep.json"
            rep = stage_or_replenish_from_zip(
                zip_path=zpath,
                staging_csv=f5k_staging,
                images_parent_dir=f5k_data,
                report_json=f5k_rep,
                target_cal=3,
                target_val=3,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=tp / "none.csv",
            )
            f5k_cands = load_staging_candidates(
                f5k_staging,
                output_html_dir=tp / "audit",
                data_dir=f5k_data,
                gallery_mode="food5k",
            )
            self.assertEqual(len(f5k_cands), 6)
            self.assertTrue(all(c["review_status"] == "pending_review" for c in f5k_cands))

            f5k_html = build_html_document(
                f5k_cands,
                file_sha256(f5k_staging),
                rep,
                gallery_mode="food5k",
            )
            self.assertIn('id="food5k-bulk-bar"', f5k_html)
            self.assertIn('id="chk-confirm-bulk-audit"', f5k_html)
            self.assertIn('id="btn-bulk-approve-remaining" disabled', f5k_html)
            self.assertIn("food5k_review_decisions.csv", f5k_html)

            # Gömülü JSON yükünü ayrıştırıp tüm adayların pending_review olarak başladığını doğrula
            marker = '<script id="candidate-data" type="application/json">'
            start = f5k_html.index(marker) + len(marker)
            end = f5k_html.index("</script>", start)
            embedded = json.loads(f5k_html[start:end])
            self.assertEqual(embedded["gallery_mode"], "food5k")
            self.assertTrue(
                all(c["review_status"] == "pending_review" for c in embedded["candidates"])
            )

    def test_12_zero_hardcoded_ftp_credentials_in_source_files(self) -> None:
        checked_files = [
            ML_DIR / "prepare_food5k_non_food.py",
            ML_DIR / "build_non_food_audit_gallery.py",
            ML_DIR / "test_food5k_non_food.py",
        ]
        for py_file in checked_files:
            content = py_file.read_text(encoding="utf-8")
            low = content.lower()
            # Açık protokol şeması veya gömülü EPFL FTP sunucu adresi kaynak kodda yer almamalıdır
            self.assertNotIn("ftp" + "://", low, f"Kaynak kodda FTP URL bulundu: {py_file.name}")
            self.assertNotIn("ftp." + "epfl", low, f"Kaynak kodda FTP sunucu adı bulundu: {py_file.name}")
            self.assertNotIn("mmspg" + "ftp", low, f"Kaynak kodda FTP bilgisi bulundu: {py_file.name}")

    def test_13_kaggle_layout_mapping_provenance_and_epfl_backward_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_epfl, tempfile.TemporaryDirectory() as tmp_kag:
            te, tk = Path(tmp_epfl), Path(tmp_kag)
            epfl_zip = te / "Food-5K.zip"
            kag_zip = tk / "archive.zip"

            build_synthetic_food5k_zip(epfl_zip, train_non_food_count=30, val_non_food_count=30)
            build_synthetic_kaggle_food5k_zip(kag_zip, train_non_food_count=30, val_non_food_count=30)

            rep_epfl = stage_or_replenish_from_zip(
                zip_path=epfl_zip,
                staging_csv=te / "staging.csv",
                images_parent_dir=te / "data",
                report_json=te / "report.json",
                target_cal=6,
                target_val=6,
                initial_reserve_count=20,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=te / "none.csv",
            )
            rep_kag = stage_or_replenish_from_zip(
                zip_path=kag_zip,
                staging_csv=tk / "staging.csv",
                images_parent_dir=tk / "data",
                report_json=tk / "report.json",
                target_cal=6,
                target_val=6,
                initial_reserve_count=20,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=tk / "none.csv",
            )

            self.assertEqual(rep_epfl["zip_inspection"]["archive_layout"], "epfl_flat")
            self.assertEqual(rep_kag["zip_inspection"]["archive_layout"], "kaggle_subdir")

            # Aynı içerik ve seed=42 ile iki biçim birebir aynı kanonik ID ve SHA-256 sırasını seçmelidir
            self.assertEqual(
                rep_epfl["untouched_reserve_queue_preview_20_per_split"],
                rep_kag["untouched_reserve_queue_preview_20_per_split"],
            )
            with open(te / "staging.csv", mode="r", encoding="utf-8", newline="") as fe:
                rows_e = list(csv.DictReader(fe))
            with open(tk / "staging.csv", mode="r", encoding="utf-8", newline="") as fk:
                rows_k = list(csv.DictReader(fk))

            self.assertEqual([r["original_id"] for r in rows_e], [r["original_id"] for r in rows_k])
            self.assertEqual([r["rgb_sha256"] for r in rows_e], [r["rgb_sha256"] for r in rows_k])
            self.assertEqual([r["image_path"] for r in rows_e], [r["image_path"] for r in rows_k])

            for rk in rows_k:
                self.assertEqual(rk["archive_layout"], "kaggle_subdir")
                sp = rk["source_split"]
                id_num = rk["original_id"].split("/0_")[1].removesuffix(".jpg")
                self.assertEqual(rk["archive_member_path"], f"{sp}/non_food/{id_num}.jpg")
                self.assertEqual(rk["source_dataset"], "epfl_food_5k")
                self.assertEqual(rk["license"], "EPFL MMSPG Academic Research Only (Non-Commercial)")
                self.assertNotIn("cc0", rk["license"].lower())

            prov = rep_kag["source_and_license_provenance"]
            self.assertIn("kaggle.com/datasets/trolukovich/food5k-image-dataset", prov["actual_download_source"])
            self.assertFalse(prov["kaggle_cc0_override_accepted"])
            self.assertFalse(prov["official_epfl_archive_byte_equivalence_verified"])

            # Galeri dosyası hiçbir değişiklik gerekmeden Kaggle staging CSV'sini doğrudan yükleyebilmeli
            kag_cands = load_staging_candidates(
                tk / "staging.csv",
                output_html_dir=tk / "audit",
                data_dir=tk / "data",
                gallery_mode="food5k",
            )
            self.assertEqual(len(kag_cands), 12)

    def test_14_kaggle_120_120_deterministic_selection_and_reserves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            t1, t2 = Path(tmp1), Path(tmp2)
            z1 = t1 / "archive.zip"
            z2 = t2 / "archive.zip"
            build_synthetic_kaggle_food5k_zip(
                z1,
                train_non_food_count=145,
                val_non_food_count=145,
                eval_non_food_count=5,
                food_per_split=3,
                img_width=140,
                img_height=140,
            )
            build_synthetic_kaggle_food5k_zip(
                z2,
                train_non_food_count=145,
                val_non_food_count=145,
                eval_non_food_count=5,
                food_per_split=3,
                img_width=140,
                img_height=140,
            )

            rep1 = stage_or_replenish_from_zip(
                zip_path=z1,
                staging_csv=t1 / "staging.csv",
                images_parent_dir=t1 / "data",
                report_json=t1 / "report.json",
                target_cal=120,
                target_val=120,
                initial_reserve_count=20,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=t1 / "none.csv",
            )
            rep2 = stage_or_replenish_from_zip(
                zip_path=z2,
                staging_csv=t2 / "staging.csv",
                images_parent_dir=t2 / "data",
                report_json=t2 / "report.json",
                target_cal=120,
                target_val=120,
                initial_reserve_count=20,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=t2 / "none.csv",
            )

            self.assertEqual(file_sha256(t1 / "staging.csv"), file_sha256(t2 / "staging.csv"))
            self.assertEqual(rep1["staging_counts"]["total_staged"], 240)
            self.assertEqual(
                rep1["staging_counts"]["by_source_split_and_status"],
                {"training": {"pending_review": 120}, "validation": {"pending_review": 120}},
            )
            self.assertEqual(len(rep1["untouched_reserve_archive_members_20_per_split"]["training"]), 20)
            self.assertEqual(len(rep1["untouched_reserve_archive_members_20_per_split"]["validation"]), 20)
            self.assertTrue(
                all(
                    m.startswith("training/non_food/")
                    for m in rep1["untouched_reserve_archive_members_20_per_split"]["training"]
                )
            )

    def test_15_kaggle_food_and_evaluation_content_strictly_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            zpath = tp / "archive.zip"
            build_synthetic_kaggle_food5k_zip(
                zpath,
                train_non_food_count=25,
                val_non_food_count=25,
                eval_non_food_count=10,
                food_per_split=8,
            )

            opened_members: list[str] = []
            orig_open = zipfile.ZipFile.open

            def spy_open(self_zf: zipfile.ZipFile, name: Any, *args: Any, **kwargs: Any) -> Any:
                m_name = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
                opened_members.append(m_name)
                low_m = m_name.lower()
                if "evaluation/" in low_m or "/food/" in f"/{low_m}":
                    raise AssertionError(f"YASAK İHLALİ: açılmaması gereken üye açıldı: {m_name}")
                return orig_open(self_zf, name, *args, **kwargs)

            with mock.patch.object(zipfile.ZipFile, "open", new=spy_open):
                rep = stage_or_replenish_from_zip(
                    zip_path=zpath,
                    staging_csv=tp / "staging.csv",
                    images_parent_dir=tp / "data",
                    report_json=tp / "report.json",
                    target_cal=5,
                    target_val=5,
                    known_10252_override=set(),
                    ood_perceptual_override=[],
                    wikimedia_staging_csv=tp / "none.csv",
                )

            self.assertEqual(len(opened_members), 10)
            self.assertEqual(
                rep["zip_inspection"]["header_counts_by_split_and_class"],
                {
                    "training": {"0": 25, "1": 8},
                    "validation": {"0": 25, "1": 8},
                    "evaluation": {"0": 10, "1": 8},
                },
            )

            with zipfile.ZipFile(zpath, mode="r") as zf:
                for forbidden_member in (
                    "training/food/0.jpg",
                    "validation/food/0.jpg",
                    "evaluation/non_food/0.jpg",
                    "evaluation/food/0.jpg",
                ):
                    with self.assertRaises(RuntimeError, msg=f"Engellenmeliydi: {forbidden_member}"):
                        read_zip_member_bounded(zf, forbidden_member, 4096)

    def test_16_mixed_inconsistent_and_invalid_kaggle_archives_rejected(self) -> None:
        valid_jpg = make_synthetic_jpeg_bytes(601)
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)

            bad_cases: list[tuple[str, dict[str, bytes]]] = [
                (
                    "mixed_epfl_and_kaggle",
                    {
                        "training/0_0.jpg": valid_jpg,
                        "validation/non_food/0.jpg": valid_jpg,
                    },
                ),
                (
                    "mixed_within_split",
                    {
                        "training/non_food/0.jpg": valid_jpg,
                        "training/0_1.jpg": valid_jpg,
                        "validation/non_food/0.jpg": valid_jpg,
                    },
                ),
                (
                    "inconsistent_root_prefix",
                    {
                        "Food-5K/training/non_food/0.jpg": valid_jpg,
                        "validation/non_food/0.jpg": valid_jpg,
                    },
                ),
                (
                    "invalid_class_folder",
                    {
                        "training/non_food/0.jpg": valid_jpg,
                        "training/unknown_class/1.jpg": valid_jpg,
                        "validation/non_food/0.jpg": valid_jpg,
                    },
                ),
                (
                    "leading_zero_ambiguous_id",
                    {
                        "training/non_food/00.jpg": valid_jpg,
                        "validation/non_food/0.jpg": valid_jpg,
                    },
                ),
            ]

            for case_name, files_map in bad_cases:
                zp = tp / f"{case_name}.zip"
                with zipfile.ZipFile(zp, "w") as zf:
                    for k, v in files_map.items():
                        zf.writestr(k, v)
                with self.assertRaises(ZipSecurityError, msg=f"Reddedilmeliydi: {case_name}"):
                    stage_or_replenish_from_zip(
                        zip_path=zp,
                        staging_csv=tp / f"{case_name}_s.csv",
                        images_parent_dir=tp / f"{case_name}_d",
                        report_json=tp / f"{case_name}_r.json",
                        target_cal=1,
                        target_val=1,
                        known_10252_override=set(),
                        ood_perceptual_override=[],
                        wikimedia_staging_csv=tp / "none.csv",
                    )

            # Kaggle ile oluşturulan staging üzerine farklı biçimli (epfl_flat) ZIP ile devam reddedilmeli
            kag_zp = tp / "ok_kag.zip"
            epfl_zp = tp / "ok_epfl.zip"
            build_synthetic_kaggle_food5k_zip(kag_zp, train_non_food_count=5, val_non_food_count=5)
            build_synthetic_food5k_zip(epfl_zp, train_non_food_count=5, val_non_food_count=5)
            stage_or_replenish_from_zip(
                zip_path=kag_zp,
                staging_csv=tp / "cross_s.csv",
                images_parent_dir=tp / "cross_d",
                report_json=tp / "cross_r.json",
                target_cal=2,
                target_val=2,
                known_10252_override=set(),
                ood_perceptual_override=[],
                wikimedia_staging_csv=tp / "none.csv",
            )
            with self.assertRaises(ZipSecurityError):
                stage_or_replenish_from_zip(
                    zip_path=epfl_zp,
                    staging_csv=tp / "cross_s.csv",
                    images_parent_dir=tp / "cross_d",
                    report_json=tp / "cross_r.json",
                    target_cal=3,
                    target_val=3,
                    known_10252_override=set(),
                    ood_perceptual_override=[],
                    wikimedia_staging_csv=tp / "none.csv",
                )

    def test_17_external_local_zip_no_ftp_no_second_copy_and_included_in_disk_budget(self) -> None:
        with tempfile.TemporaryDirectory() as ext_dl_dir, tempfile.TemporaryDirectory() as work_dir:
            ext_zip = Path(ext_dl_dir) / "archive.zip"
            wp = Path(work_dir)
            build_synthetic_kaggle_food5k_zip(ext_zip, train_non_food_count=8, val_non_food_count=8)
            ext_zip_size = ext_zip.stat().st_size

            clean_env = {k: v for k, v in os.environ.items() if not k.startswith("FOOD5K_FTP_")}
            with mock.patch.dict(os.environ, clean_env, clear=True):
                with mock.patch(
                    "prepare_food5k_non_food.ftplib.FTP",
                    side_effect=AssertionError("Yerel ZIP mevcutken FTP çağrılmamalıdır!"),
                ):
                    resolved_zip = download_food5k_zip_from_official_ftp(ext_zip)
                    self.assertEqual(resolved_zip, ext_zip)

                    rep = stage_or_replenish_from_zip(
                        zip_path=ext_zip,
                        staging_csv=wp / "staging.csv",
                        images_parent_dir=wp / "data",
                        report_json=wp / "report.json",
                        target_cal=3,
                        target_val=3,
                        known_10252_override=set(),
                        ood_perceptual_override=[],
                        wikimedia_staging_csv=wp / "none.csv",
                    )

            # Çalışma dizini altında ikinci bir .zip kopyası oluşturulmamalıdır
            copied_zips = list(wp.rglob("*.zip"))
            self.assertEqual(copied_zips, [])

            # Harici klasördeki archive.zip toplam disk bütçesi hesabına dahil edilmelidir
            self.assertEqual(rep["disk_usage"]["zip_archive_bytes"], ext_zip_size)
            self.assertTrue(rep["disk_usage"]["zip_archive_included_in_budget"])
            self.assertGreater(rep["disk_usage"]["combined_non_food_bytes"], ext_zip_size)

            workspace_base = rep["disk_usage"]["workspace_non_food_bytes_excluding_external_zip"]
            # Harici ZIP dahil edildiğinde aşılacak bir bütçe vererek dahil edildiğini kanıtla
            budget_without_ext_zip_would_fit = workspace_base + (ext_zip_size // 2)
            with self.assertRaises(RuntimeError) as b_ctx:
                stage_or_replenish_from_zip(
                    zip_path=ext_zip,
                    staging_csv=wp / "staging2.csv",
                    images_parent_dir=wp / "data2",
                    report_json=wp / "report2.json",
                    target_cal=2,
                    target_val=2,
                    budget_limit=budget_without_ext_zip_would_fit,
                    known_10252_override=set(),
                    ood_perceptual_override=[],
                    wikimedia_staging_csv=wp / "none.csv",
                )
            self.assertIn("disk bütçesi aşıldı", str(b_ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
