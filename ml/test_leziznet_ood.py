#!/usr/bin/env python3
"""
NutriAI — Alt Aşama 4A.3: LezizNet Türk Mutfağı OOD Sentetik Çevrimdışı Test Paketi
====================================================================================
Gerçek `$HOME/Downloads/1782763696129-LezizNet.tar.gz` arşivine dokunmadan, yalnızca
`tempfile.TemporaryDirectory` içinde oluşturulan sentetik `.tar.gz` arşivleriyle tüm
güvenlik, grup bazlı veri ayrımı, kilitli bağımsız test izolasyonu, yedek mekanizması,
UTF-8 BOM uyumluluğu, kolaj üretimi ve atomik rollback kurallarını doğrular.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from typing import Any
import unittest

import numpy as np
from PIL import Image

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from build_leziznet_review_pack import (
    MAX_IMAGES_PER_COLLAGE,
    build_class_collages,
    load_dev_staging_for_review,
)
from prepare_leziznet_ood import (
    APPROVED_12_CLASSES,
    ArchiveIntegrityError,
    DecisionConflictError,
    DecisionValidationError,
    FinalizationGateError,
    GroupSplitInfeasibleError,
    InsufficientCandidatesError,
    LEZIZNET_DECISION_REQUIRED_COLUMNS,
    PROTECTED_10_CSVS,
    TarSecurityError,
    file_sha256,
    finalize_leziznet_indexes,
    prepare_leziznet_staging,
    snapshot_protected_10_csvs,
    sync_review_and_replenish,
    validate_leziznet_image_in_memory,
    verify_existing_leziznet_state,
)

METADATA_TSV_COLUMNS = [
    "filepath",
    "filename",
    "source",
    "origin_scrape",
    "source_id",
    "title",
    "food_name",
    "label_confidence",
    "food_name_source",
    "query_used",
    "creator",
    "source_url",
    "license",
    "license_url",
    "flickr_tags",
    "clarifai_tags",
    "description",
    "food_score",
]


_SYNTHETIC_JPEG_CACHE: dict[tuple[int, int, int, int], bytes] = {}


def make_synthetic_jpeg(
    seed_num: int,
    *,
    width: int = 320,
    height: int = 256,
    quality: int = 85,
) -> bytes:
    """Farklı pHash/dHash üreten hızlı, önbellekli deterministik RGB JPEG oluşturur."""
    cache_key = (seed_num, width, height, quality)
    cached = _SYNTHETIC_JPEG_CACHE.get(cache_key)
    if cached is not None:
        return cached
    rng = np.random.default_rng(seed_num + 50_000)
    grid_h = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    rep_y = (height + 7) // 8
    rep_x = (width + 7) // 8
    coarse = np.repeat(np.repeat(grid_h, rep_y, axis=0), rep_x, axis=1)[:height, :width, :]
    fine = rng.integers(0, 45, size=(height, width, 3), dtype=np.uint8)
    arr = np.clip(coarse.astype(np.int16) + fine.astype(np.int16) - 22, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    im.close()
    raw = buf.getvalue()
    _SYNTHETIC_JPEG_CACHE[cache_key] = raw
    return raw


def make_near_dup_jpeg(base_jpeg: bytes) -> bytes:
    """Farklı SHA-256 ama çok küçük pHash/dHash uzaklığına sahip yakın-tekrar JPEG üretir."""
    with Image.open(io.BytesIO(base_jpeg)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.int16)
    tweaked = np.clip(arr + 2, 0, 255).astype(np.uint8)
    tweaked[0, 0, 0] = np.uint8(255 - int(tweaked[0, 0, 0]))
    out = Image.fromarray(tweaked, mode="RGB")
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=87)
    out.close()
    return buf.getvalue()


def add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(payload)
    info.type = tarfile.REGTYPE
    tf.addfile(info, io.BytesIO(payload))


def build_synthetic_leziznet_archive(
    archive_path: Path,
    *,
    classes: list[str] = APPROVED_12_CLASSES,
    per_class_count: int = 8,
    extra_rows: list[tuple[dict[str, str], bytes | None]] | None = None,
    creator_fn: Any = None,
    title_fn: Any = None,
    food_score_fn: Any = None,
) -> tuple[str, list[dict[str, str]]]:
    """
    `LezizNet/metadata.tsv` + `LezizNet/images/*.jpg` yapısında sentetik `.tar.gz` üretir
    ve `(archive_sha256, metadata_rows)` döndürür.
    """
    meta_rows: list[dict[str, str]] = []
    images_to_write: list[tuple[str, bytes]] = []

    seed_counter = 1
    for c_idx, cls_name in enumerate(classes):
        for i in range(per_class_count):
            seed_counter += 1
            fname = f"ov_{c_idx:02d}_{i:03d}.jpg"
            creator = (
                creator_fn(cls_name, i)
                if creator_fn is not None
                else f"creator_{c_idx:02d}_{i:02d}"
            )
            title = (
                title_fn(cls_name, i)
                if title_fn is not None
                else f"Authentic {cls_name} plate sample {alpha_tag(i)}"
            )
            fscore = (
                food_score_fn(cls_name, i)
                if food_score_fn is not None
                else (0.62 if i == per_class_count - 1 else 0.94)
            )
            row = {
                "filepath": f"images/{fname}",
                "filename": fname,
                "source": "wikimedia",
                "origin_scrape": "openverse",
                "source_id": f"sid-{c_idx:02d}-{i:03d}",
                "title": title,
                "food_name": cls_name,
                "label_confidence": "high",
                "food_name_source": "title/tags",
                "query_used": cls_name,
                "creator": creator,
                "source_url": f"https://commons.wikimedia.org/w/index.php?curid={100000 + seed_counter}",
                "license": "CC-BY-SA 4.0",
                "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                "flickr_tags": "",
                "clarifai_tags": "",
                "description": "",
                "food_score": f"{fscore:.4f}",
            }
            meta_rows.append(row)
            images_to_write.append((f"LezizNet/images/{fname}", make_synthetic_jpeg(seed_counter * 17)))

    if extra_rows:
        for r_dict, img_bytes in extra_rows:
            meta_rows.append(r_dict)
            if img_bytes is not None:
                images_to_write.append((f"LezizNet/{r_dict['filepath']}", img_bytes))

    tsv_buf = io.StringIO(newline="")
    writer = csv.DictWriter(
        tsv_buf, fieldnames=METADATA_TSV_COLUMNS, delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    for r in meta_rows:
        writer.writerow({k: r.get(k, "") for k in METADATA_TSV_COLUMNS})
    tsv_bytes = tsv_buf.getvalue().encode("utf-8")

    with tarfile.open(archive_path, mode="w:gz", compresslevel=1) as tf:
        dir_root = tarfile.TarInfo("LezizNet")
        dir_root.type = tarfile.DIRTYPE
        tf.addfile(dir_root)
        add_bytes_to_tar(tf, "LezizNet/LICENSE", b"CC BY-SA 4.0\n")
        add_bytes_to_tar(tf, "LezizNet/metadata.tsv", tsv_bytes)
        for arc_p, payload in images_to_write:
            add_bytes_to_tar(tf, arc_p, payload)

    return file_sha256(archive_path), meta_rows


def alpha_tag(idx: int) -> str:
    letters = "abcdefghijklmnopqrstuvwxyz"
    return letters[idx % len(letters)] + letters[(idx // len(letters)) % len(letters)]


def write_decisions_file(
    path: Path,
    rows: list[dict[str, str]],
    *,
    with_utf8_bom: bool = False,
) -> None:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(
        buf, fieldnames=LEZIZNET_DECISION_REQUIRED_COLUMNS, lineterminator="\n"
    )
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    enc = "utf-8-sig" if with_utf8_bom else "utf-8"
    path.write_bytes(buf.getvalue().encode(enc))


def run_prepare_in_temp(
    tp: Path,
    archive_path: Path,
    archive_sha: str,
    **kwargs: Any,
) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "archive_path": archive_path,
        "expected_archive_sha256": archive_sha,
        "target_per_split": 2,
        "group_mode": "creator_series",
        "data_dir": tp / "data",
        "dev_staging_csv": tp / "hybrid_cal" / "dev_staging.csv",
        "reserve_state_json": tp / "hybrid_cal" / "reserve_state.json",
        "test_pool_csv": tp / "hybrid_cal" / "test_pool.csv",
        "report_json": tp / "outputs" / "report.json",
        "collages_dir": tp / "outputs" / "audit" / "collages",
        "review_html": tp / "outputs" / "audit" / "review.html",
        "known_sha_override": set(),
        "perceptual_refs_override": [],
    }
    defaults.update(kwargs)
    return prepare_leziznet_staging(**defaults)


class TestLezizNetOODOffline(unittest.TestCase):
    """Alt Aşama 4A.3 zorunlu 16 sentetik çevrimdışı test senaryosu."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._baseline_10_csvs = snapshot_protected_10_csvs()
        if len(cls._baseline_10_csvs) != 10:
            raise AssertionError(
                f"Beklenen 10 korunan proje CSV dosyası, bulunan: {len(cls._baseline_10_csvs)}"
            )

    @classmethod
    def tearDownClass(cls) -> None:
        after = snapshot_protected_10_csvs()
        if after != cls._baseline_10_csvs:
            raise AssertionError("Korunan 10 proje CSV dosyasından biri test sırasında değişti!")

    def test_01_deterministic_seed42_selection_and_priority_collages(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            t1, t2 = Path(d1), Path(d2)
            arc1 = t1 / "leziz.tar.gz"
            arc2 = t2 / "leziz.tar.gz"

            # poğaça ve kokoreç daha az yedeğe sahip olsun ki öncelik sıralaması da doğrulansın
            sha1, _ = build_synthetic_leziznet_archive(arc1, per_class_count=8)
            sha2, _ = build_synthetic_leziznet_archive(arc2, per_class_count=8)

            rep1 = run_prepare_in_temp(t1, arc1, sha1, target_per_split=2)
            rep2 = run_prepare_in_temp(t2, arc2, sha2, target_per_split=2)

            self.assertEqual(
                file_sha256(t1 / "hybrid_cal" / "dev_staging.csv"),
                file_sha256(t2 / "hybrid_cal" / "dev_staging.csv"),
            )
            self.assertEqual(
                file_sha256(t1 / "hybrid_cal" / "test_pool.csv"),
                file_sha256(t2 / "hybrid_cal" / "test_pool.csv"),
            )

            # poğaça ve kokoreç kolaj sıralamasında ilk 2 sırada olmalı
            collages = rep1["review_pack"]["collages"]
            self.assertEqual(collages[0]["food_name"], "poğaça")
            self.assertEqual(collages[1]["food_name"], "kokoreç")
            self.assertTrue(all(c["image_count"] <= MAX_IMAGES_PER_COLLAGE for c in collages))

            # >30 görsel olduğunda kolajın en fazla 30 görselle sayfalara bölündüğünü doğrula
            many_cands = load_dev_staging_for_review(
                t1 / "hybrid_cal" / "dev_staging.csv", data_dir=t1 / "data"
            )
            # 35 sentetik kartı tek sınıfa kopyalayarak <=30 sayfalama sınırını test et
            synthetic_35 = []
            for idx in range(35):
                base = dict(many_cands[idx % len(many_cands)])
                base["record_id"] = f"lzn_pogaca_{idx + 1:03d}"
                base["food_name"] = "poğaça"
                synthetic_35.append(base)
            paginated = build_class_collages(
                synthetic_35, collages_dir=t1 / "paginated_collages"
            )
            self.assertEqual([p["image_count"] for p in paginated], [30, 5])
            self.assertEqual(len(paginated[0]["record_ids"]), 30)

    def test_02_class_balance_and_food_score_not_hard_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            arc = tp / "leziz.tar.gz"
            # Tüm adaylara food_score = 0.35 (< 0.80) ver -> food_score katı eşik olmadığından elenmemeli!
            sha, _ = build_synthetic_leziznet_archive(
                arc,
                per_class_count=6,
                food_score_fn=lambda _c, _i: 0.35,
            )
            rep = run_prepare_in_temp(tp, arc, sha, target_per_split=2)
            self.assertEqual(rep["total_staged_dev_images"], 12 * 4)

            with open(tp / "hybrid_cal" / "dev_staging.csv", encoding="utf-8") as f:
                dev_rows = list(csv.DictReader(f))
            with open(tp / "hybrid_cal" / "test_pool.csv", encoding="utf-8") as f:
                tst_rows = list(csv.DictReader(f))

            for cls in APPROVED_12_CLASSES:
                c_cal = [r for r in dev_rows if r["food_name"] == cls and r["target_split"] == "dev_cal"]
                c_val = [r for r in dev_rows if r["food_name"] == cls and r["target_split"] == "dev_val"]
                c_tst = [r for r in tst_rows if r["food_name"] == cls and r["pool_role"] == "primary_test_candidate"]
                self.assertEqual(len(c_cal), 2)
                self.assertEqual(len(c_val), 2)
                self.assertEqual(len(c_tst), 2)
                self.assertTrue(all("dusuk_food_score:0.35" in r["attention_flags"] for r in c_cal))

    def test_03_group_based_split_isolation_creator_series_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            arc = tp / "leziz.tar.gz"
            # Her sınıfta 4 fotoğrafçı, her fotoğrafçının 2 seri fotoğrafı ("series 01", "series 02") -> 8 görsel (4 seri × 2)
            sha, _ = build_synthetic_leziznet_archive(
                arc,
                per_class_count=8,
                creator_fn=lambda cls, i: f"photog_{cls}_{i // 2}",
                title_fn=lambda cls, i: f"{cls} studio series {(i % 2) + 1:02d}",
            )

            sub = tp / "run_series"
            run_prepare_in_temp(sub, arc, sha, target_per_split=2, group_mode="creator_series")
            with open(sub / "hybrid_cal" / "dev_staging.csv", encoding="utf-8") as f:
                dev_rows = list(csv.DictReader(f))
            with open(sub / "hybrid_cal" / "test_pool.csv", encoding="utf-8") as f:
                tst_rows = list(csv.DictReader(f))

            self.assertTrue(all(r["group_mode"] == "creator_series" for r in dev_rows + tst_rows))
            cal_grps = {r["group_id"] for r in dev_rows if r["target_split"] == "dev_cal"}
            val_grps = {r["group_id"] for r in dev_rows if r["target_split"] == "dev_val"}
            tst_grps = {r["group_id"] for r in tst_rows}
            self.assertEqual(len(cal_grps & val_grps), 0)
            self.assertEqual(len(cal_grps & tst_grps), 0)
            self.assertEqual(len(val_grps & tst_grps), 0)

            # Her seri (2 fotoğraf) tek bir bölümde kalmalı
            split_by_gid: dict[str, set[str]] = {}
            for r in dev_rows:
                split_by_gid.setdefault(r["group_id"], set()).add(r["target_split"])
            for r in tst_rows:
                split_by_gid.setdefault(r["group_id"], set()).add("test_reserve")
            self.assertTrue(all(len(v) == 1 for v in split_by_gid.values()))

            # creator_strict artık onaylı değildir ve reddedilmelidir
            with self.assertRaises(ValueError):
                run_prepare_in_temp(
                    tp / "run_strict", arc, sha, target_per_split=2, group_mode="creator_strict"
                )
            self.assertFalse((tp / "run_strict" / "hybrid_cal" / "dev_staging.csv").exists())

    def test_04_cross_split_hash_and_group_collision_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            arc = tp / "leziz.tar.gz"
            sha, _ = build_synthetic_leziznet_archive(arc, per_class_count=6)
            run_prepare_in_temp(tp, arc, sha, target_per_split=2)

            dev_csv = tp / "hybrid_cal" / "dev_staging.csv"
            tst_csv = tp / "hybrid_cal" / "test_pool.csv"
            with open(dev_csv, encoding="utf-8") as f:
                dev_rows = list(csv.DictReader(f))
            with open(tst_csv, encoding="utf-8") as f:
                tst_rows = list(csv.DictReader(f))

            cal_shas = {r["original_sha256"] for r in dev_rows if r["target_split"] == "dev_cal"}
            val_shas = {r["original_sha256"] for r in dev_rows if r["target_split"] == "dev_val"}
            tst_shas = {r["original_sha256"] for r in tst_rows}
            self.assertEqual(len(cal_shas & val_shas), 0)
            self.assertEqual(len(cal_shas & tst_shas), 0)
            self.assertEqual(len(val_shas & tst_shas), 0)

    def test_05_missing_metadata_and_explicit_butter_sculpture_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            arc = tp / "leziz.tar.gz"
            good_jpg = make_synthetic_jpeg(9991)
            extra = [
                # 1) Boş creator -> elenmeli (eksik bilgi uydurulmamalı)
                (
                    {
                        "filepath": "images/missing_creator.jpg",
                        "filename": "missing_creator.jpg",
                        "source": "wikimedia",
                        "origin_scrape": "openverse",
                        "source_id": "sid-miss-cr",
                        "title": "Kaymak plate",
                        "food_name": "kaymak",
                        "label_confidence": "high",
                        "food_name_source": "title/tags",
                        "query_used": "kaymak",
                        "creator": "",
                        "source_url": "https://commons.wikimedia.org/w/index.php?curid=1",
                        "license": "CC-BY-SA 4.0",
                        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                        "food_score": "0.95",
                    },
                    make_synthetic_jpeg(9992),
                ),
                # 2) Boş license -> elenmeli
                (
                    {
                        "filepath": "images/missing_lic.jpg",
                        "filename": "missing_lic.jpg",
                        "source": "wikimedia",
                        "origin_scrape": "openverse",
                        "source_id": "sid-miss-lic",
                        "title": "Pide",
                        "food_name": "pide",
                        "label_confidence": "high",
                        "food_name_source": "title/tags",
                        "query_used": "pide",
                        "creator": "author_x",
                        "source_url": "https://commons.wikimedia.org/w/index.php?curid=2",
                        "license": "",
                        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                        "food_score": "0.95",
                    },
                    make_synthetic_jpeg(9993),
                ),
                # 3) Kumpir tereyağı heykeli açık hariç tutma kaydı
                (
                    {
                        "filepath": "images/ov_4efb9948-b6e.jpg",
                        "filename": "ov_4efb9948-b6e.jpg",
                        "source": "flickr",
                        "origin_scrape": "openverse",
                        "source_id": "sid-butter-1",
                        "title": "The butter sculptures I",
                        "food_name": "kumpir",
                        "label_confidence": "high",
                        "food_name_source": "title/tags",
                        "query_used": "kumpir",
                        "creator": "sculptor_author",
                        "source_url": "https://www.flickr.com/photos/u/11111",
                        "license": "CC-BY 2.0",
                        "license_url": "https://creativecommons.org/licenses/by/2.0/",
                        "food_score": "0.3125",
                    },
                    good_jpg,
                ),
            ]
            # 4) Sucuk tatlı varyantları (açık etiketli) -> hariç tutulmalı; belirsizler havuzda kalmalı
            def _sucuk_row(fn: str, idx: int, title: str, desc: str = "", tags: str = "") -> dict[str, str]:
                return {
                    "filepath": f"images/{fn}",
                    "filename": fn,
                    "source": "wikimedia",
                    "origin_scrape": "openverse",
                    "source_id": f"sid-sucuk-{idx}",
                    "title": title,
                    "food_name": "sucuk",
                    "label_confidence": "high",
                    "food_name_source": "title/tags",
                    "query_used": "sucuk",
                    "creator": f"sucuk_cr_{idx}",
                    "source_url": f"https://commons.wikimedia.org/w/index.php?curid={5000 + idx}",
                    "license": "CC-BY-SA 4.0",
                    "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                    "description": desc,
                    "flickr_tags": tags,
                    "food_score": "0.93",
                }

            extra += [
                (_sucuk_row("sweet_1.jpg", 1, "Cevizli sucuk"), make_synthetic_jpeg(9801)),
                (_sucuk_row("sweet_2.jpg", 2, "Cevizli Sucuk, pestil and köme"), make_synthetic_jpeg(9802)),
                (_sucuk_row("sweet_3.jpg", 3, "Pestil"), make_synthetic_jpeg(9803)),
                (_sucuk_row("sweet_4.jpg", 4, "Market stall", tags="turkey cevizlisucuk walnut"), make_synthetic_jpeg(9804)),
                (_sucuk_row("amb_1.jpg", 5, ""), make_synthetic_jpeg(9805)),
                (_sucuk_row("amb_2.jpg", 6, "Sucuk"), make_synthetic_jpeg(9806)),
                (_sucuk_row("amb_3.jpg", 7, "afyon"), make_synthetic_jpeg(9807)),
            ]
            sha, _ = build_synthetic_leziznet_archive(arc, per_class_count=6, extra_rows=extra)
            rep = run_prepare_in_temp(tp, arc, sha, target_per_split=2)

            rejs = rep["audit_summary"]["rejections_by_class"]
            self.assertEqual(rejs["kaymak"].get("missing_or_invalid_metadata"), 1)
            self.assertEqual(rejs["pide"].get("missing_or_invalid_metadata"), 1)
            self.assertEqual(rejs["kumpir"].get("explicit_known_mislabel"), 1)
            self.assertEqual(rejs["sucuk"].get("explicit_sweet_sucuk_variant"), 4)
            excl = rep["audit_summary"]["explicit_exclusions"]
            excl_files = [e["filename"] for e in excl]
            self.assertIn("ov_4efb9948-b6e.jpg", excl_files)
            for fn in ("sweet_1.jpg", "sweet_2.jpg", "sweet_3.jpg", "sweet_4.jpg"):
                self.assertIn(fn, excl_files)
            for fn in ("amb_1.jpg", "amb_2.jpg", "amb_3.jpg"):
                self.assertNotIn(fn, excl_files)
            self.assertTrue(
                all(e["reason"].startswith("explicit_sweet_sucuk_variant:") for e in excl if e["filename"].startswith("sweet_"))
            )
            # 6 sentetik + 3 belirsiz sucuk adayı havuzda kalmalı
            self.assertEqual(rep["audit_summary"]["eligible_counts_by_class"]["sucuk"], 9)

            # Başlıksız belirsiz örnek staging/test havuzunda dikkat bayrağı taşımalı
            with open(tp / "hybrid_cal" / "dev_staging.csv", encoding="utf-8") as f:
                all_rows = list(csv.DictReader(f))
            with open(tp / "hybrid_cal" / "test_pool.csv", encoding="utf-8") as f:
                all_rows += list(csv.DictReader(f))
            state = json.loads((tp / "hybrid_cal" / "reserve_state.json").read_text(encoding="utf-8"))
            for sp in state["dev_reserves_by_class"]["sucuk"].values():
                all_rows += sp
            amb1 = [r for r in all_rows if r["original_filename"] == "amb_1.jpg"]
            self.assertEqual(len(amb1), 1)
            self.assertIn("basliksiz_gorsel_icerik_kontrolu", amb1[0]["attention_flags"])

    def test_06_corrupt_disguised_and_pixel_bomb_images_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            arc = tp / "leziz.tar.gz"

            png_buf = io.BytesIO()
            Image.new("RGB", (340, 280), (50, 90, 120)).save(png_buf, format="PNG")

            rng = np.random.default_rng(777)
            tile = rng.integers(0, 256, size=(510, 510, 3), dtype=np.uint8)
            bomb_im = Image.fromarray(np.tile(tile, (10, 10, 1)), mode="RGB")
            bomb_buf = io.BytesIO()
            bomb_im.save(bomb_buf, format="JPEG", quality=35)
            bomb_im.close()

            def _mk_row(fn: str, idx: int) -> dict[str, str]:
                return {
                    "filepath": f"images/{fn}",
                    "filename": fn,
                    "source": "wikimedia",
                    "origin_scrape": "openverse",
                    "source_id": f"sid-bad-{idx}",
                    "title": f"Bad sample {idx}",
                    "food_name": "sucuk",
                    "label_confidence": "high",
                    "food_name_source": "title/tags",
                    "query_used": "sucuk",
                    "creator": f"bad_cr_{idx}",
                    "source_url": f"https://commons.wikimedia.org/w/index.php?curid={900 + idx}",
                    "license": "CC-BY-SA 4.0",
                    "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                    "food_score": "0.90",
                }

            extra = [
                (_mk_row("corrupt.jpg", 1), b"\xff\xd8\xff\xe0truncated_broken_stream"),
                (_mk_row("disguised_png.jpg", 2), png_buf.getvalue()),
                (_mk_row("pixel_bomb_26mp.jpg", 3), bomb_buf.getvalue()),
            ]
            sha, _ = build_synthetic_leziznet_archive(arc, per_class_count=6, extra_rows=extra)
            rep = run_prepare_in_temp(tp, arc, sha, target_per_split=2)

            sucuk_rejs = rep["audit_summary"]["rejections_by_class"]["sucuk"]
            self.assertGreaterEqual(sum(sucuk_rejs.values()), 3)
            self.assertEqual(sucuk_rejs.get("pixel_bomb_exceeds_25mp"), 1)

    def test_07_orientation_independent_minimum_resolution(self) -> None:
        # <224 kısa kenar reddedilmeli
        with self.assertRaises(ValueError) as c1:
            validate_leziznet_image_in_memory(make_synthetic_jpeg(1, width=240, height=203), ".jpg")
        self.assertIn("low_resolution_short_lt_224", str(c1.exception))

        # >=224 ama <256x320 reddedilmeli
        with self.assertRaises(ValueError) as c2:
            validate_leziznet_image_in_memory(make_synthetic_jpeg(2, width=300, height=260), ".jpg")
        self.assertIn("low_resolution_lt_256x320", str(c2.exception))

        # Hem 320x256 (yatay) hem 256x320 (dikey) yön bağımsız olarak KABUL edilmeli
        land = validate_leziznet_image_in_memory(make_synthetic_jpeg(3, width=320, height=256), ".jpg")
        port = validate_leziznet_image_in_memory(make_synthetic_jpeg(4, width=256, height=320), ".jpg")
        self.assertEqual((land["short_edge"], land["long_edge"]), (256, 320))
        self.assertEqual((port["short_edge"], port["long_edge"]), (256, 320))

    def test_08_unsafe_tar_members_archive_sha256_and_no_extractall_or_textiowrapper(self) -> None:
        # 1) AST kontrolü: prepare_leziznet_ood.py içinde extractall veya TextIOWrapper bulunmamalı
        src = (ML_DIR / "prepare_leziznet_ood.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("extractall", "TextIOWrapper"):
                self.fail(f"Yasaklı çağrı tespit edildi: {node.attr}")
            if isinstance(node, ast.Name) and node.id == "TextIOWrapper":
                self.fail("Python 3.13 akış hatasına yol açan TextIOWrapper kullanılmamalıdır!")

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            valid_arc = tp / "valid.tar.gz"
            build_synthetic_leziznet_archive(valid_arc, per_class_count=6)

            # 2) Yanlış arşiv SHA-256 reddedilmeli
            with self.assertRaises(ArchiveIntegrityError):
                run_prepare_in_temp(tp / "bad_sha", valid_arc, "0" * 64, target_per_split=2)

            # 3) Kötücül tar üyeleri reddedilmeli
            def _assert_bad_tar(case_name: str, mutator: Any) -> None:
                bad_p = tp / f"{case_name}.tar.gz"
                with tarfile.open(bad_p, mode="w:gz") as tf:
                    mutator(tf)
                bad_sha = file_sha256(bad_p)
                with self.assertRaises(TarSecurityError, msg=f"Reddedilmeliydi: {case_name}"):
                    run_prepare_in_temp(tp / case_name, bad_p, bad_sha, target_per_split=2)

            def _traversal(tf: tarfile.TarFile) -> None:
                add_bytes_to_tar(tf, "LezizNet/../../evil.jpg", b"bad")

            def _abspath(tf: tarfile.TarFile) -> None:
                add_bytes_to_tar(tf, "/etc/passwd", b"bad")

            def _windrive(tf: tarfile.TarFile) -> None:
                add_bytes_to_tar(tf, "C:\\Windows\\win.ini", b"bad")

            def _symlink(tf: tarfile.TarFile) -> None:
                ti = tarfile.TarInfo("LezizNet/images/sym.jpg")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "/etc/passwd"
                tf.addfile(ti)

            def _hardlink(tf: tarfile.TarFile) -> None:
                ti = tarfile.TarInfo("LezizNet/images/hlink.jpg")
                ti.type = tarfile.LNKTYPE
                ti.linkname = "LezizNet/LICENSE"
                tf.addfile(ti)

            def _fifo(tf: tarfile.TarFile) -> None:
                ti = tarfile.TarInfo("LezizNet/images/pipe")
                ti.type = tarfile.FIFOTYPE
                tf.addfile(ti)

            for cname, fn in (
                ("traversal", _traversal),
                ("abspath", _abspath),
                ("windrive", _windrive),
                ("symlink", _symlink),
                ("hardlink", _hardlink),
                ("fifo", _fifo),
            ):
                _assert_bad_tar(cname, fn)

    def test_09_exact_and_perceptual_near_duplicate_elimination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            arc = tp / "leziz.tar.gz"

            known_ext_jpg = make_synthetic_jpeg(8100)
            known_ext_sha = hashlib.sha256(known_ext_jpg).hexdigest()

            base_jpg = make_synthetic_jpeg(8200)
            near_intra_jpg = make_near_dup_jpeg(base_jpg)
            near_cross_jpg = make_near_dup_jpeg(base_jpg)

            ext_ref_jpg = make_synthetic_jpeg(8300)
            ext_ref_info = validate_leziznet_image_in_memory(ext_ref_jpg, ".jpg")
            near_ext_jpg = make_near_dup_jpeg(ext_ref_jpg)

            def _row(fn: str, cls: str, idx: int) -> dict[str, str]:
                return {
                    "filepath": f"images/{fn}",
                    "filename": fn,
                    "source": "wikimedia",
                    "origin_scrape": "openverse",
                    "source_id": f"sid-dup-{idx}",
                    "title": f"Dup test {idx}",
                    "food_name": cls,
                    "label_confidence": "high",
                    "food_name_source": "title/tags",
                    "query_used": cls,
                    "creator": f"dup_cr_{idx}",
                    "source_url": f"https://commons.wikimedia.org/w/index.php?curid={700 + idx}",
                    "license": "CC-BY-SA 4.0",
                    "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                    "food_score": "0.96",
                }

            extra = [
                (_row("ext_exact.jpg", "pide", 1), known_ext_jpg),
                (_row("base_orig.jpg", "kadayıf", 2), base_jpg),
                (_row("exact_int.jpg", "kadayıf", 3), base_jpg),
                (_row("near_intra.jpg", "kadayıf", 4), near_intra_jpg),
                (_row("near_cross.jpg", "künefe", 5), near_cross_jpg),
                (_row("near_ext.jpg", "menemen", 6), near_ext_jpg),
            ]
            sha, _ = build_synthetic_leziznet_archive(arc, per_class_count=6, extra_rows=extra)
            rep = run_prepare_in_temp(
                tp,
                arc,
                sha,
                target_per_split=2,
                known_sha_override={known_ext_sha},
                perceptual_refs_override=[
                    {
                        "ref_id": "ood:synthetic_ref",
                        "phash_64": ext_ref_info["phash_64"],
                        "dhash_64": ext_ref_info["dhash_64"],
                    }
                ],
            )
            rejs = rep["audit_summary"]["rejections_by_class"]
            self.assertEqual(rejs["pide"].get("exact_duplicate_sha_or_source"), 1)
            self.assertEqual(rejs["kadayıf"].get("exact_duplicate_sha_or_source"), 1)
            self.assertEqual(rejs["kadayıf"].get("near_duplicate_within_leziznet"), 1)
            self.assertEqual(rejs["künefe"].get("near_duplicate_within_leziznet"), 1)
            self.assertEqual(rejs["menemen"].get("near_duplicate_against_existing_datasets"), 1)

    def test_10_reserve_replenishment_only_for_deficient_classes_and_incremental_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            arc = tp / "leziz.tar.gz"
            sha, _ = build_synthetic_leziznet_archive(arc, per_class_count=9)

            # 1) Önce yalnızca öncelikli poğaça ve kokoreç sınıflarını incelemeye çıkar
            rep_partial = run_prepare_in_temp(
                tp, arc, sha, target_per_split=2, stage_classes=["poğaça", "kokoreç"]
            )
            self.assertEqual(rep_partial["total_staged_dev_images"], 8)  # 2 sınıf × (2+2)

            # 2) Kalan 10 sınıfı mevcut durumu bozmadan tamamla
            rep_full = run_prepare_in_temp(tp, arc, sha, target_per_split=2)
            self.assertEqual(rep_full["total_staged_dev_images"], 48)  # 12 sınıf × (2+2)

            dev_csv = tp / "hybrid_cal" / "dev_staging.csv"
            with open(dev_csv, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

            # poğaça dev_cal'dan 1 rejected, kokoreç dev_val'dan 1 uncertain_review; diğerleri approved
            decs = []
            pog_rejected = False
            kok_uncertain = False
            for r in rows:
                st = "approved"
                if r["food_name"] == "poğaça" and r["target_split"] == "dev_cal" and not pog_rejected:
                    st = "rejected"
                    pog_rejected = True
                elif r["food_name"] == "kokoreç" and r["target_split"] == "dev_val" and not kok_uncertain:
                    st = "uncertain_review"
                    kok_uncertain = True
                decs.append(
                    {
                        "record_id": r["record_id"],
                        "food_name": r["food_name"],
                        "target_split": r["target_split"],
                        "review_status": st,
                        "review_reason": "test_reason" if st != "approved" else "",
                        "reviewer_note": "",
                        "rgb_sha256": r["rgb_sha256"],
                        "updated_at": "2026-12-12T10:00:00Z",
                    }
                )
            dec_path = tp / "decisions_round1.csv"
            write_decisions_file(dec_path, decs)

            sync_res = sync_review_and_replenish(
                decisions_csv=dec_path,
                archive_path=arc,
                expected_archive_sha256=sha,
                data_dir=tp / "data",
                dev_staging_csv=dev_csv,
                reserve_state_json=tp / "hybrid_cal" / "reserve_state.json",
                report_json=tp / "outputs" / "report.json",
                collages_dir=tp / "outputs" / "audit" / "collages",
                review_html=tp / "outputs" / "audit" / "review.html",
            )
            # Yalnızca eksik kalan 2 sınıf için 1'er yeni aday üretilmeli ve pending_review başlamalı!
            self.assertEqual(sync_res["newly_replenished_count"], 2)
            self.assertEqual(sync_res["replenished_classes"], ["kokoreç", "poğaça"])
            self.assertEqual(sync_res["status_counts"]["pending_review"], 2)

    def test_11_utf8_bom_compatibility_and_previous_decision_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            arc = tp / "leziz.tar.gz"
            sha, _ = build_synthetic_leziznet_archive(arc, per_class_count=6)
            run_prepare_in_temp(tp, arc, sha, target_per_split=2)

            dev_csv = tp / "hybrid_cal" / "dev_staging.csv"
            with open(dev_csv, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

            decs_bom = [
                {
                    "record_id": r["record_id"],
                    "food_name": r["food_name"],
                    "target_split": r["target_split"],
                    "review_status": "approved",
                    "review_reason": "",
                    "reviewer_note": "Türkçe karakterli BOM testi: şğüöçıİ",
                    "rgb_sha256": r["rgb_sha256"],
                    "updated_at": "2026-12-12T11:00:00Z",
                }
                for r in rows
            ]
            bom_csv = tp / "bom_decisions.csv"
            write_decisions_file(bom_csv, decs_bom, with_utf8_bom=True)
            self.assertTrue(bom_csv.read_bytes().startswith(b"\xef\xbb\xbf"))

            res1 = sync_review_and_replenish(
                decisions_csv=bom_csv,
                archive_path=arc,
                expected_archive_sha256=sha,
                data_dir=tp / "data",
                dev_staging_csv=dev_csv,
                reserve_state_json=tp / "hybrid_cal" / "reserve_state.json",
                report_json=tp / "outputs" / "report.json",
                collages_dir=tp / "outputs" / "audit" / "collages",
                review_html=tp / "outputs" / "audit" / "review.html",
            )
            self.assertEqual(res1["decision_summary"]["newly_applied_or_changed"], 48)

            # Aynı BOM'suz dosyanın tekrar uygulanması idempotent olmalı
            nobom_csv = tp / "nobom_decisions.csv"
            write_decisions_file(nobom_csv, decs_bom, with_utf8_bom=False)
            res2 = sync_review_and_replenish(
                decisions_csv=nobom_csv,
                archive_path=arc,
                expected_archive_sha256=sha,
                data_dir=tp / "data",
                dev_staging_csv=dev_csv,
                reserve_state_json=tp / "hybrid_cal" / "reserve_state.json",
                report_json=tp / "outputs" / "report.json",
                collages_dir=tp / "outputs" / "audit" / "collages",
                review_html=tp / "outputs" / "audit" / "review.html",
            )
            self.assertEqual(res2["decision_summary"]["unchanged_idempotent"], 48)

            # Önceki kararın override bayrağı olmadan sessizce ezilmesi engellenmeli
            conflict = [dict(x) for x in decs_bom]
            conflict[0]["review_status"] = "rejected"
            conflict_csv = tp / "conflict.csv"
            write_decisions_file(conflict_csv, conflict)
            with self.assertRaises(DecisionConflictError):
                sync_review_and_replenish(
                    decisions_csv=conflict_csv,
                    allow_decision_override=False,
                    archive_path=arc,
                    expected_archive_sha256=sha,
                    data_dir=tp / "data",
                    dev_staging_csv=dev_csv,
                    reserve_state_json=tp / "hybrid_cal" / "reserve_state.json",
                    report_json=tp / "outputs" / "report.json",
                    collages_dir=tp / "outputs" / "audit" / "collages",
                    review_html=tp / "outputs" / "audit" / "review.html",
                )

    def test_12_manual_approval_mandatory_before_finalize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            arc = tp / "leziz.tar.gz"
            sha, _ = build_synthetic_leziznet_archive(arc, per_class_count=6)
            run_prepare_in_temp(tp, arc, sha, target_per_split=2)

            dev_csv = tp / "hybrid_cal" / "dev_staging.csv"
            tst_csv = tp / "hybrid_cal" / "test_pool.csv"
            out_cal = tp / "hybrid_cal" / "final_cal.csv"
            out_val = tp / "hybrid_cal" / "final_val.csv"
            out_tst = tp / "hybrid_cal" / "final_test_manifest.csv"

            # Tüm yeni adaylar pending_review olmalı
            with open(dev_csv, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertTrue(all(r["review_status"] == "pending_review" for r in rows))

            # Onay bayrağı olmadan finalize reddedilmeli
            with self.assertRaises(FinalizationGateError):
                finalize_leziznet_indexes(
                    confirm_review_completed=False,
                    target_per_split=2,
                    data_dir=tp / "data",
                    dev_staging_csv=dev_csv,
                    test_pool_csv=tst_csv,
                    out_dev_cal_csv=out_cal,
                    out_dev_val_csv=out_val,
                    out_test_manifest_csv=out_tst,
                )

            # Onay bayrağı verilse bile pending_review varken reddedilmeli
            with self.assertRaises(FinalizationGateError):
                finalize_leziznet_indexes(
                    confirm_review_completed=True,
                    target_per_split=2,
                    data_dir=tp / "data",
                    dev_staging_csv=dev_csv,
                    test_pool_csv=tst_csv,
                    out_dev_cal_csv=out_cal,
                    out_dev_val_csv=out_val,
                    out_test_manifest_csv=out_tst,
                )
            self.assertFalse(out_cal.exists())

    def test_13_independent_test_reserve_isolation_and_unreviewed_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            arc = tp / "leziz.tar.gz"
            sha, _ = build_synthetic_leziznet_archive(arc, per_class_count=7)
            run_prepare_in_temp(tp, arc, sha, target_per_split=2)

            dev_csv = tp / "hybrid_cal" / "dev_staging.csv"
            tst_csv = tp / "hybrid_cal" / "test_pool.csv"
            html_path = tp / "outputs" / "audit" / "review.html"

            # 1) Diskte hiçbir test görseli çıkarılmamış olmalı
            extracted = list((tp / "data" / "leziznet_ood").rglob("*.jpg"))
            self.assertEqual(len(extracted), 48)
            self.assertTrue(all("test" not in str(p).lower() for p in extracted))

            # 2) HTML galeride hiçbir test_reserve kaydı veya dosya adı bulunmamalı
            html_text = html_path.read_text(encoding="utf-8")
            with open(tst_csv, encoding="utf-8") as f:
                tst_rows = list(csv.DictReader(f))
            self.assertGreaterEqual(len(tst_rows), 24)
            for tr in tst_rows:
                self.assertNotIn(tr["record_id"], html_text)
                self.assertNotIn(tr["original_filename"], html_text)
                self.assertEqual(tr["review_status"], "locked_unreviewed_phase5")

            # 3) Galeri yükleyicisine zorla test_reserve satırı verilirse hata fırlatmalı
            tampered_csv = tp / "tampered_with_test.csv"
            with open(dev_csv, encoding="utf-8") as f:
                tampered_rows = list(csv.DictReader(f))
            tampered_rows[0]["target_split"] = "test_reserve"
            with open(tampered_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(tampered_rows[0].keys()))
                w.writeheader()
                w.writerows(tampered_rows)
            with self.assertRaises(RuntimeError):
                load_dev_staging_for_review(tampered_csv, data_dir=tp / "data")

            # 4) Geliştirme adayları onaylanıp finalize edildiğinde test manifesti HÂLÂ unreviewed kalmalı
            with open(dev_csv, encoding="utf-8") as f:
                clean_dev = list(csv.DictReader(f))
            approve_decs = [
                {
                    "record_id": r["record_id"],
                    "food_name": r["food_name"],
                    "target_split": r["target_split"],
                    "review_status": "approved",
                    "review_reason": "",
                    "reviewer_note": "",
                    "rgb_sha256": r["rgb_sha256"],
                    "updated_at": "2026-12-12T12:00:00Z",
                }
                for r in clean_dev
            ]
            dec_f = tp / "approve_all_dev.csv"
            write_decisions_file(dec_f, approve_decs)
            sync_review_and_replenish(
                decisions_csv=dec_f,
                archive_path=arc,
                expected_archive_sha256=sha,
                data_dir=tp / "data",
                dev_staging_csv=dev_csv,
                reserve_state_json=tp / "hybrid_cal" / "reserve_state.json",
                report_json=tp / "outputs" / "report.json",
                collages_dir=tp / "outputs" / "audit" / "collages",
                review_html=html_path,
            )

            verify_res = verify_existing_leziznet_state(
                data_dir=tp / "data", dev_staging_csv=dev_csv, test_pool_csv=tst_csv
            )
            self.assertEqual(verify_res["dev_status_counts"], {"approved": 48})

            out_cal = tp / "hybrid_cal" / "final_cal.csv"
            out_val = tp / "hybrid_cal" / "final_val.csv"
            out_tst = tp / "hybrid_cal" / "final_test_manifest.csv"
            fin = finalize_leziznet_indexes(
                confirm_review_completed=True,
                target_per_split=2,
                data_dir=tp / "data",
                dev_staging_csv=dev_csv,
                test_pool_csv=tst_csv,
                out_dev_cal_csv=out_cal,
                out_dev_val_csv=out_val,
                out_test_manifest_csv=out_tst,
            )
            self.assertEqual(fin["dev_cal_approved_count"], 24)
            self.assertEqual(fin["dev_val_approved_count"], 24)
            self.assertEqual(fin["test_reserve_primary_locked_count"], 24)

            with open(out_tst, encoding="utf-8") as f:
                final_test_rows = list(csv.DictReader(f))
            self.assertTrue(
                all(r["review_status"] == "locked_unreviewed_phase5" for r in final_test_rows)
            )

    def test_14_atomic_rollback_on_sync_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            arc = tp / "leziz.tar.gz"
            sha, _ = build_synthetic_leziznet_archive(arc, per_class_count=9)
            rep = run_prepare_in_temp(tp, arc, sha, target_per_split=2)

            dev_csv = tp / "hybrid_cal" / "dev_staging.csv"
            state_json = tp / "hybrid_cal" / "reserve_state.json"
            rep_json = tp / "outputs" / "report.json"

            snap_csv_sha = file_sha256(dev_csv)
            snap_state_sha = file_sha256(state_json)
            snap_rep_sha = file_sha256(rep_json)
            snap_files = sorted(
                (str(p.relative_to(tp / "data")), file_sha256(p))
                for p in (tp / "data" / "leziznet_ood").rglob("*.jpg")
            )

            with open(dev_csv, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

            # 2 kaydı reddederek 2 yedek çekilmesini tetikle, ancak bütçeyi 1. yedekten sonra patlat!
            decs = []
            rej_cnt = 0
            for r in rows:
                st = "approved"
                if r["food_name"] == "pide" and r["target_split"] == "dev_cal" and rej_cnt < 2:
                    st = "rejected"
                    rej_cnt += 1
                decs.append(
                    {
                        "record_id": r["record_id"],
                        "food_name": r["food_name"],
                        "target_split": r["target_split"],
                        "review_status": st,
                        "review_reason": "test",
                        "reviewer_note": "",
                        "rgb_sha256": r["rgb_sha256"],
                        "updated_at": "2026-12-12T13:00:00Z",
                    }
                )
            dec_f = tp / "rej2.csv"
            write_decisions_file(dec_f, decs)

            one_img_bytes = (tp / "data" / rows[0]["image_path"]).stat().st_size
            cur_ws_bytes = rep["disk_usage"]["workspace_ood_and_nonfood_total_bytes"]
            tight_budget = cur_ws_bytes + one_img_bytes + 4100

            with self.assertRaises(RuntimeError):
                sync_review_and_replenish(
                    decisions_csv=dec_f,
                    archive_path=arc,
                    expected_archive_sha256=sha,
                    data_dir=tp / "data",
                    dev_staging_csv=dev_csv,
                    reserve_state_json=state_json,
                    report_json=rep_json,
                    collages_dir=tp / "outputs" / "audit" / "collages",
                    review_html=tp / "outputs" / "audit" / "review.html",
                    workspace_budget_limit=tight_budget,
                )

            self.assertEqual(file_sha256(dev_csv), snap_csv_sha)
            self.assertEqual(file_sha256(state_json), snap_state_sha)
            self.assertEqual(file_sha256(rep_json), snap_rep_sha)
            after_files = sorted(
                (str(p.relative_to(tp / "data")), file_sha256(p))
                for p in (tp / "data" / "leziznet_ood").rglob("*.jpg")
            )
            self.assertEqual(after_files, snap_files)

    def test_15_safe_halt_without_relaxation_when_group_or_quota_infeasible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)

            # Durum A: cacık sınıfındaki tüm 8 görsel tek fotoğrafçının ("E4024") FARKLI serilerinden ->
            # creator_series modunda ayrım yapılabilir olmalı (aynı fotoğrafçı farklı bölümlerde olabilir).
            arc_single_cr = tp / "single_creator.tar.gz"
            sha_cr, _ = build_synthetic_leziznet_archive(
                arc_single_cr,
                per_class_count=8,
                creator_fn=lambda cls, i: "E4024" if cls == "cacık" else f"cr_{cls}_{i}",
                title_fn=lambda cls, i: f"Distinct dish {cls} {alpha_tag(i)} city {alpha_tag(i + 5)}",
            )
            rep_a = run_prepare_in_temp(
                tp / "series_multi_ok", arc_single_cr, sha_cr, target_per_split=2
            )
            self.assertIn(
                "e4024",
                rep_a["audit_summary"]["global_group_partition"]["multi_split_distinct_series_creators"],
            )

            # Durum B: Tek bir çekim serisi ("Antakya series 01..08") tüm sınıfı kaplıyorsa
            # creator_series modu da kuralı GEVŞETMEDEN GroupSplitInfeasibleError ile durmalı!
            arc_single_ser = tp / "single_series.tar.gz"
            sha_ser, _ = build_synthetic_leziznet_archive(
                arc_single_ser,
                per_class_count=8,
                creator_fn=lambda cls, i: "Dosseman" if cls == "kadayıf" else f"cr_{cls}_{i}",
                title_fn=lambda cls, i: (
                    f"Antakya Tel kadayif preparation series A in 2008 {i + 1:02d}"
                    if cls == "kadayıf"
                    else f"Distinct {cls} {alpha_tag(i)}"
                ),
            )
            with self.assertRaises(GroupSplitInfeasibleError):
                run_prepare_in_temp(
                    tp / "series_fail",
                    arc_single_ser,
                    sha_ser,
                    target_per_split=2,
                    group_mode="creator_series",
                )
            self.assertFalse((tp / "series_fail" / "hybrid_cal" / "dev_staging.csv").exists())

            # Durum C: Yedek tükenmesinde başka bölümden veya test_reserve'den çalmadan durmalı
            arc_tight = tp / "tight.tar.gz"
            sha_t, _ = build_synthetic_leziznet_archive(arc_tight, per_class_count=6)  # 2+2+2 (0 yedek!)
            run_prepare_in_temp(tp / "tight_run", arc_tight, sha_t, target_per_split=2)
            dev_csv = tp / "tight_run" / "hybrid_cal" / "dev_staging.csv"
            with open(dev_csv, encoding="utf-8") as f:
                t_rows = list(csv.DictReader(f))
            decs_exhaust = [
                {
                    "record_id": r["record_id"],
                    "food_name": r["food_name"],
                    "target_split": r["target_split"],
                    "review_status": "rejected" if idx == 0 else "approved",
                    "review_reason": "bad" if idx == 0 else "",
                    "reviewer_note": "",
                    "rgb_sha256": r["rgb_sha256"],
                    "updated_at": "2026-12-12T14:00:00Z",
                }
                for idx, r in enumerate(t_rows)
            ]
            dec_ex_p = tp / "exhaust.csv"
            write_decisions_file(dec_ex_p, decs_exhaust)
            with self.assertRaises(InsufficientCandidatesError):
                sync_review_and_replenish(
                    decisions_csv=dec_ex_p,
                    archive_path=arc_tight,
                    expected_archive_sha256=sha_t,
                    data_dir=tp / "tight_run" / "data",
                    dev_staging_csv=dev_csv,
                    reserve_state_json=tp / "tight_run" / "hybrid_cal" / "reserve_state.json",
                    report_json=tp / "tight_run" / "outputs" / "report.json",
                    collages_dir=tp / "tight_run" / "outputs" / "audit" / "collages",
                    review_html=tp / "tight_run" / "outputs" / "audit" / "review.html",
                )

    def test_17_cross_class_shooting_series_locked_to_same_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)

            def _cross_row(fn: str, cls: str, idx: int, title: str, creator: str, url: str) -> dict[str, str]:
                return {
                    "filepath": f"images/{fn}",
                    "filename": fn,
                    "source": "flickr",
                    "origin_scrape": "openverse",
                    "source_id": f"sid-cross-{idx}",
                    "title": title,
                    "food_name": cls,
                    "label_confidence": "high",
                    "food_name_source": "title/tags",
                    "query_used": cls,
                    "creator": creator,
                    "source_url": url,
                    "license": "CC-BY 2.0",
                    "license_url": "https://creativecommons.org/licenses/by/2.0/",
                    "food_score": "0.95",
                }

            # A) Aynı restoran çekim serisi (yakın Flickr ID) 3 farklı sınıfta + başlık kökü serisi 2 sınıfta
            extra = [
                (_cross_row("x_pide.jpg", "pide", 1, "Lunch A", "travel_blogger",
                            "https://www.flickr.com/photos/tb/5000010"), make_synthetic_jpeg(7001)),
                (_cross_row("x_cacik.jpg", "cacık", 2, "Lunch B", "travel_blogger",
                            "https://www.flickr.com/photos/tb/5000012"), make_synthetic_jpeg(7002)),
                (_cross_row("x_kunefe.jpg", "künefe", 3, "Dessert C", "travel_blogger",
                            "https://www.flickr.com/photos/tb/5000015"), make_synthetic_jpeg(7003)),
                (_cross_row("y_menemen.jpg", "menemen", 4, "Istanbul trip 01", "Trip Photographer",
                            "https://commons.wikimedia.org/w/index.php?curid=880001"), make_synthetic_jpeg(7004)),
                (_cross_row("y_sucuk.jpg", "sucuk", 5, "Istanbul trip 02", "Trip Photographer",
                            "https://commons.wikimedia.org/w/index.php?curid=880002"), make_synthetic_jpeg(7005)),
            ]
            arc = tp / "cross.tar.gz"
            sha, _ = build_synthetic_leziznet_archive(arc, per_class_count=8, extra_rows=extra)
            rep = run_prepare_in_temp(tp / "run_cross", arc, sha, target_per_split=2)

            part = rep["audit_summary"]["global_group_partition"]
            self.assertEqual(part["group_mode"], "creator_series")
            self.assertEqual(part["cross_class_shared_series_count"], 2)

            run_dir = tp / "run_cross" / "hybrid_cal"
            all_rows: list[dict[str, Any]] = []
            with open(run_dir / "dev_staging.csv", encoding="utf-8") as f:
                all_rows += list(csv.DictReader(f))
            with open(run_dir / "test_pool.csv", encoding="utf-8") as f:
                all_rows += list(csv.DictReader(f))
            state = json.loads((run_dir / "reserve_state.json").read_text(encoding="utf-8"))
            for cls_res in state["dev_reserves_by_class"].values():
                for sp_entries in cls_res.values():
                    all_rows += sp_entries
            by_fn = {r["original_filename"]: r for r in all_rows}

            tb = [by_fn[f] for f in ("x_pide.jpg", "x_cacik.jpg", "x_kunefe.jpg")]
            self.assertEqual(len({r["group_id"] for r in tb}), 1)
            self.assertEqual(len({r["target_split"] for r in tb}), 1)
            self.assertEqual(len({r["food_name"] for r in tb}), 3)

            tp_rows = [by_fn[f] for f in ("y_menemen.jpg", "y_sucuk.jpg")]
            self.assertEqual(len({r["group_id"] for r in tp_rows}), 1)
            self.assertEqual(len({r["target_split"] for r in tp_rows}), 1)

            # 12 sınıfın birleşiminde her küresel grup yalnızca TEK bölümde bulunmalı
            splits_by_gid: dict[str, set[str]] = {}
            for r in all_rows:
                splits_by_gid.setdefault(r["group_id"], set()).add(r["target_split"])
            self.assertTrue(all(len(v) == 1 for v in splits_by_gid.values()))

            # B) Sınıflar arası dev seri: pide ve kaymak sınıflarının 6 adayından 4'ü aynı
            #    "Festival NN" çekim serisine ait (toplam 8 fotoğraf, 2 sınıf). Seri parçalanmadan
            #    her iki sınıfta da dev_cal>=2, dev_val>=2, test_reserve>=2 sağlanamaz ->
            #    GroupSplitInfeasibleError ve sıfır dosya (kural gevşetilmez).
            arc_big = tp / "cross_big.tar.gz"
            sha_big, _ = build_synthetic_leziznet_archive(
                arc_big,
                per_class_count=6,
                creator_fn=lambda cls, i: (
                    "festival_shooter" if cls in ("pide", "kaymak") and i < 4 else f"cr_{cls}_{i}"
                ),
                title_fn=lambda cls, i: (
                    f"Festival {i + 1:02d}"
                    if cls in ("pide", "kaymak") and i < 4
                    else f"Distinct {cls} {alpha_tag(i)}"
                ),
            )
            with self.assertRaises(GroupSplitInfeasibleError) as big_ctx:
                run_prepare_in_temp(tp / "run_big", arc_big, sha_big, target_per_split=2)
            self.assertIn("KÜRESEL", str(big_ctx.exception))
            self.assertFalse((tp / "run_big" / "hybrid_cal" / "dev_staging.csv").exists())
            self.assertFalse((tp / "run_big" / "hybrid_cal" / "test_pool.csv").exists())

    def test_16_protected_10_existing_csvs_unchanged(self) -> None:
        current = snapshot_protected_10_csvs()
        self.assertEqual(len(current), len(PROTECTED_10_CSVS))
        self.assertEqual(current, self._baseline_10_csvs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
