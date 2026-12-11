#!/usr/bin/env python3
"""
NutriAI — Alt Aşama 4A.3: LezizNet Sınıf Bazlı Numaralandırılmış Kolaj ve Hızlı İnceleme Aracı
===============================================================================================
Geliştirme (`dev_cal` + `dev_val`) adayları için:
  1. Sınıf bazında, dar yedek marjlı sınıflar (`poğaça`, `kokoreç`, ...) en başta olacak şekilde
     bir kolajda EN FAZLA 30 görsel (`MAX_IMAGES_PER_COLLAGE = 30`) içeren, her kutuda sıra
     numarası ve `record_id` bilgisi açıkça okunabilen numaralandırılmış JPEG kolajlar üretir.
  2. %100 çevrimdışı, XSS-güvenli, `approved` / `rejected` / `uncertain_review` / `pending_review`
     durumlarını `record_id + rgb_sha256` kilidiyle yöneten sade HTML inceleme sayfası üretir.

Güvenlik Kuralı:
  - Kilitli bağımsız test (`test_reserve`) adayları ve yedekleri bu araca kesinlikle dahil edilmez;
    girdi satırları arasında `test_reserve` tespit edilirse çalışma zamanı hatası fırlatılır.
  - Mevcut `ml/build_non_food_audit_gallery.py` (Alt Aşama 4A.2) dosyasına dokunulmamış, geriye
    dönük uyumluluk riskini sıfırlamak için Türk mutfağı OOD kolaj iş akışına özel ayrı ve sade
    bir modül tercih edilmiştir.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

ML_DIR = Path(__file__).resolve().parent
DATA_DIR = ML_DIR / "data"
OUTPUTS_DIR = ML_DIR / "outputs"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from prepare_non_food_dataset import VALID_REVIEW_STATUSES, atomic_write_bytes, file_sha256

MAX_IMAGES_PER_COLLAGE = 30
COLLAGE_COLUMNS = 5
TILE_WIDTH = 340
TILE_IMG_HEIGHT = 240
TILE_HEADER_HEIGHT = 54
TILE_FOOTER_HEIGHT = 36
TILE_HEIGHT = TILE_HEADER_HEIGHT + TILE_IMG_HEIGHT + TILE_FOOTER_HEIGHT
TILE_GAP = 14
SHEET_TITLE_HEIGHT = 64

DEFAULT_DEV_STAGING_CSV = DATA_DIR / "hybrid_calibration" / "leziznet_ood_dev_staging.csv"
DEFAULT_AUDIT_DIR = OUTPUTS_DIR / "leziznet_ood_audit"
DEFAULT_COLLAGES_DIR = DEFAULT_AUDIT_DIR / "collages"
DEFAULT_REVIEW_HTML = DEFAULT_AUDIT_DIR / "leziznet_review.html"

SAFE_DEV_REL_IMAGE_RE = re.compile(r"^leziznet_ood/dev/[a-z0-9_]+/[A-Za-z0-9._-]+\.jpg$")

# Dar marjlı sınıfları en öne çıkaran varsayılan inceleme öncelik sırası
DEFAULT_CLASS_REVIEW_PRIORITY = [
    "poğaça",
    "kokoreç",
    "kumpir",
    "sütlaç",
    "cacık",
    "menemen",
    "künefe",
    "kaymak",
    "dondurma",
    "kadayıf",
    "pide",
    "sucuk",
]

CLASS_SLUGS_ASCII = {
    "kadayıf": "kadayif",
    "pide": "pide",
    "dondurma": "dondurma",
    "kaymak": "kaymak",
    "menemen": "menemen",
    "künefe": "kunefe",
    "sütlaç": "sutlac",
    "kumpir": "kumpir",
    "cacık": "cacik",
    "kokoreç": "kokorec",
    "poğaça": "pogaca",
    "sucuk": "sucuk",
}

STATUS_COLORS_RGB = {
    "pending_review": (100, 116, 139),
    "approved": (34, 197, 94),
    "rejected": (239, 68, 68),
    "uncertain_review": (245, 158, 11),
}


def slugify_class_name(cls_name: str) -> str:
    if cls_name in CLASS_SLUGS_ASCII:
        return CLASS_SLUGS_ASCII[cls_name]
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ ", "cgiosuCGIOSU_")
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", cls_name.translate(tr_map)).strip("_").lower()
    return cleaned or "class"


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def safe_json_for_html_script(data: Any) -> str:
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def safe_http_url(url: str) -> str:
    cleaned = (url or "").strip()
    if cleaned.startswith(("https://", "http://")):
        if any(ch in cleaned for ch in ('"', "'", "<", ">", "\r", "\n", "\t", " ")):
            return ""
        return cleaned
    return ""


def load_dev_staging_for_review(
    staging_csv: Path,
    *,
    data_dir: Path = DATA_DIR,
) -> list[dict[str, Any]]:
    """
    Yalnızca geliştirme (`dev_cal`, `dev_val`) adaylarını yükler ve doğrular.
    Kilitli `test_reserve` kaydı tespit edilirse anında hata fırlatır.
    """
    if not staging_csv.is_file():
        raise FileNotFoundError(f"LezizNet geliştirme staging CSV bulunamadı: {staging_csv}")

    with open(staging_csv, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("Staging CSV başlık satırı boş.")
        rows = [dict(r) for r in reader]

    seen_ids: set[str] = set()
    validated_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(rows, start=1):
        rec_id = (row.get("record_id") or "").strip()
        if not rec_id or rec_id in seen_ids:
            raise ValueError(f"Satır {idx}: boş veya mükerrer record_id={rec_id!r}")
        seen_ids.add(rec_id)

        target_split = (row.get("target_split") or "").strip()
        if target_split == "test_reserve" or "test" in target_split.lower():
            raise RuntimeError(
                f"KESİN YASAK İHLALİ: Bağımsız test adayı ({rec_id}, split={target_split!r}) "
                "Aşama 4 kalibrasyon inceleme galerisine veya kolajlarına dahil edilemez!"
            )
        if target_split not in ("dev_cal", "dev_val"):
            raise ValueError(f"Satır {idx} ({rec_id}): geçersiz target_split={target_split!r}")

        status = (row.get("review_status") or "").strip()
        if status not in VALID_REVIEW_STATUSES:
            raise ValueError(f"Satır {idx} ({rec_id}): geçersiz review_status={status!r}")

        rel_img = (row.get("image_path") or "").strip().replace("\\", "/")
        if not SAFE_DEV_REL_IMAGE_RE.match(rel_img):
            raise ValueError(f"Satır {idx} ({rec_id}): güvenli olmayan image_path={rel_img!r}")

        abs_img = data_dir / rel_img
        if not abs_img.is_file():
            raise FileNotFoundError(f"Satır {idx} ({rec_id}): görsel dosyası eksik: {abs_img}")

        expected_sha = (row.get("rgb_sha256") or "").strip().lower()
        if file_sha256(abs_img) != expected_sha:
            raise ValueError(f"Satır {idx} ({rec_id}): görsel SHA-256 uyuşmazlığı!")

        validated_rows.append(
            {
                **row,
                "record_id": rec_id,
                "food_name": (row.get("food_name") or "").strip(),
                "target_split": target_split,
                "review_status": status,
                "image_path": rel_img,
                "abs_image_path": abs_img,
                "rgb_sha256": expected_sha,
            }
        )

    return validated_rows


def order_classes_by_priority(
    class_names: list[str],
    reserve_counts_by_class: dict[str, int] | None = None,
) -> list[str]:
    priority_index = {c: idx for idx, c in enumerate(DEFAULT_CLASS_REVIEW_PRIORITY)}

    def _sort_key(c: str) -> tuple[int, int, str]:
        if reserve_counts_by_class is not None and c in reserve_counts_by_class:
            # En düşük yedekli sınıflar (poğaça, kokoreç) her zaman en başta
            is_top_two = 0 if c in ("poğaça", "kokoreç") else 1
            return (is_top_two, reserve_counts_by_class[c], f"{priority_index.get(c, 999):03d}_{c}")
        return (0, priority_index.get(c, 999), c)

    return sorted(set(class_names), key=_sort_key)


def build_class_collages(
    candidates: list[dict[str, Any]],
    *,
    collages_dir: Path = DEFAULT_COLLAGES_DIR,
    max_per_collage: int = MAX_IMAGES_PER_COLLAGE,
    reserve_counts_by_class: dict[str, int] | None = None,
    only_classes: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Sınıf bazında, bir sayfada en fazla `max_per_collage` (<= 30) görsel bulunan ve her kutuda
    sıra numarası + `record_id` açıkça görünen numaralandırılmış JPEG kolajlar üretir.
    """
    if max_per_collage <= 0 or max_per_collage > MAX_IMAGES_PER_COLLAGE:
        raise ValueError(f"max_per_collage 1..{MAX_IMAGES_PER_COLLAGE} aralığında olmalıdır.")

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        if c.get("target_split") not in ("dev_cal", "dev_val"):
            raise RuntimeError("Bağımsız test adayları kolaja dahil edilemez!")
        by_class[c["food_name"]].append(c)

    ordered_classes = order_classes_by_priority(
        list(by_class.keys()),
        reserve_counts_by_class=reserve_counts_by_class,
    )

    collages_dir.mkdir(parents=True, exist_ok=True)
    font_title = _load_font(20)
    font_rec = _load_font(15)
    font_meta = _load_font(12)

    generated_collages: list[dict[str, Any]] = []

    for cls_rank, cls_name in enumerate(ordered_classes, start=1):
        if only_classes is not None and cls_name not in only_classes:
            continue

        cls_items = sorted(
            by_class[cls_name],
            key=lambda r: (
                0 if r["review_status"] == "pending_review" else 1,
                0 if r["target_split"] == "dev_cal" else 1,
                r["record_id"],
            ),
        )
        slug = slugify_class_name(cls_name)
        total_pages = max(1, math.ceil(len(cls_items) / float(max_per_collage)))

        # Eski fazla sayfa dosyaları varsa temizle
        for old_p in collages_dir.glob(f"{cls_rank:02d}_{slug}_p*.jpg"):
            old_p.unlink(missing_ok=True)

        for page_idx in range(total_pages):
            chunk = cls_items[page_idx * max_per_collage : (page_idx + 1) * max_per_collage]
            cols = min(COLLAGE_COLUMNS, max(1, len(chunk)))
            rows_cnt = math.ceil(len(chunk) / float(cols))

            canvas_w = TILE_GAP + cols * (TILE_WIDTH + TILE_GAP)
            canvas_h = SHEET_TITLE_HEIGHT + TILE_GAP + rows_cnt * (TILE_HEIGHT + TILE_GAP)

            sheet = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
            draw = ImageDraw.Draw(sheet)

            res_note = ""
            if reserve_counts_by_class is not None and cls_name in reserve_counts_by_class:
                res_note = f" | Dev Yedek: {reserve_counts_by_class[cls_name]}"
            header_txt = (
                f"[{cls_rank:02d}] Sınıf: {cls_name} — Sayfa {page_idx + 1}/{total_pages} "
                f"({len(chunk)} görsel, tavan <= {max_per_collage}{res_note})"
            )
            draw.rectangle([0, 0, canvas_w, SHEET_TITLE_HEIGHT], fill=(30, 41, 59))
            draw.text((18, 20), header_txt, fill=(241, 245, 249), font=font_title)

            for local_i, item in enumerate(chunk):
                global_i = page_idx * max_per_collage + local_i + 1
                r_i = local_i // cols
                c_i = local_i % cols
                x0 = TILE_GAP + c_i * (TILE_WIDTH + TILE_GAP)
                y0 = SHEET_TITLE_HEIGHT + TILE_GAP + r_i * (TILE_HEIGHT + TILE_GAP)
                x1 = x0 + TILE_WIDTH
                y1 = y0 + TILE_HEIGHT

                st = item["review_status"]
                border_rgb = STATUS_COLORS_RGB.get(st, (100, 116, 139))

                draw.rectangle([x0, y0, x1, y1], fill=(30, 41, 59), outline=border_rgb, width=3)
                draw.rectangle([x0 + 2, y0 + 2, x1 - 2, y0 + TILE_HEADER_HEIGHT], fill=(39, 53, 73))

                # Görünür sıra numarası + record_id
                rec_line = f"#{global_i:02d}  {item['record_id']}"
                split_line = (
                    f"{item['target_split']} | {st} | fs={item.get('food_score', '')}"
                )
                draw.text((x0 + 10, y0 + 8), rec_line, fill=(56, 189, 248), font=font_rec)
                draw.text((x0 + 10, y0 + 31), split_line[:46], fill=(203, 213, 225), font=font_meta)

                # Kırpmasız görsel kutusu
                img_box_y0 = y0 + TILE_HEADER_HEIGHT + 2
                img_box_y1 = img_box_y0 + TILE_IMG_HEIGHT - 4
                draw.rectangle([x0 + 4, img_box_y0, x1 - 4, img_box_y1], fill=(2, 6, 23))

                with Image.open(item["abs_image_path"]) as raw_im:
                    oriented = ImageOps.exif_transpose(raw_im)
                    rgb_im = oriented.convert("RGB")
                    thumb = ImageOps.contain(
                        rgb_im,
                        (TILE_WIDTH - 12, TILE_IMG_HEIGHT - 8),
                        method=Image.Resampling.LANCZOS,
                    )
                    paste_x = x0 + (TILE_WIDTH - thumb.width) // 2
                    paste_y = img_box_y0 + ((TILE_IMG_HEIGHT - 4) - thumb.height) // 2
                    sheet.paste(thumb, (paste_x, paste_y))
                    thumb.close()
                    rgb_im.close()
                    if oriented is not raw_im:
                        oriented.close()

                # Alt bilgi satırı: dikkat bayrağı veya kısaltılmış başlık
                flags = (item.get("attention_flags") or "").strip()
                title_short = (item.get("title") or "").strip()
                footer_txt = f"! {flags}" if flags else (title_short or item.get("creator", ""))
                footer_color = (251, 191, 36) if flags else (148, 163, 184)
                draw.text(
                    (x0 + 10, y1 - TILE_FOOTER_HEIGHT + 10),
                    footer_txt[:44],
                    fill=footer_color,
                    font=font_meta,
                )

            out_name = f"{cls_rank:02d}_{slug}_p{page_idx + 1:02d}.jpg"
            out_path = collages_dir / out_name
            buf_bytes_io = Path(out_path)
            import io as _io

            mem = _io.BytesIO()
            sheet.save(mem, format="JPEG", quality=88, optimize=True)
            sheet.close()
            atomic_write_bytes(buf_bytes_io, mem.getvalue())

            generated_collages.append(
                {
                    "food_name": cls_name,
                    "class_priority_rank": cls_rank,
                    "page": page_idx + 1,
                    "total_pages": total_pages,
                    "image_count": len(chunk),
                    "record_ids": [x["record_id"] for x in chunk],
                    "collage_path": str(out_path),
                    "collage_filename": out_name,
                }
            )

    return generated_collages


def build_leziznet_review_html(
    candidates: list[dict[str, Any]],
    *,
    collages: list[dict[str, Any]],
    staging_sha256: str,
    output_html: Path = DEFAULT_REVIEW_HTML,
    reserve_counts_by_class: dict[str, int] | None = None,
) -> Path:
    """
    Yalnızca geliştirme adaylarını içeren, sınıf bazlı numaralandırılmış kolajlarla entegre,
    %100 çevrimdışı ve XSS-güvenli HTML hızlı inceleme arayüzünü oluşturur.
    """
    output_html.parent.mkdir(parents=True, exist_ok=True)
    ordered_classes = order_classes_by_priority(
        [c["food_name"] for c in candidates],
        reserve_counts_by_class=reserve_counts_by_class,
    )
    cls_rank_map = {c: i for i, c in enumerate(ordered_classes)}

    sorted_cands = sorted(
        candidates,
        key=lambda c: (
            cls_rank_map.get(c["food_name"], 999),
            0 if c["target_split"] == "dev_cal" else 1,
            c["record_id"],
        ),
    )

    serializable_cands = []
    for c in sorted_cands:
        if c["target_split"] not in ("dev_cal", "dev_val"):
            raise RuntimeError("Bağımsız test adayları HTML inceleme sayfasına dahil edilemez!")
        rel_src = os.path.relpath(c["abs_image_path"], start=output_html.parent).replace("\\", "/")
        serializable_cands.append(
            {
                "record_id": c["record_id"],
                "food_name": c["food_name"],
                "target_split": c["target_split"],
                "group_id": c.get("group_id", ""),
                "creator": c.get("creator", ""),
                "title": c.get("title", ""),
                "source": c.get("source", ""),
                "source_id": c.get("source_id", ""),
                "source_url": safe_http_url(c.get("source_url", "")),
                "license": c.get("license", ""),
                "license_url": safe_http_url(c.get("license_url", "")),
                "food_score": c.get("food_score", ""),
                "attention_flags": c.get("attention_flags", ""),
                "width": c.get("width", ""),
                "height": c.get("height", ""),
                "html_img_src": rel_src,
                "rgb_sha256": c["rgb_sha256"],
                "review_status": c["review_status"],
                "review_reason": c.get("review_reason", ""),
                "reviewer_note": c.get("reviewer_note", ""),
                "reviewed_at_utc": c.get("reviewed_at_utc", ""),
            }
        )

    serializable_collages = []
    for col in collages:
        rel_col = os.path.relpath(Path(col["collage_path"]), start=output_html.parent).replace("\\", "/")
        serializable_collages.append({**col, "html_collage_src": rel_col})

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "schema_version": "4A.3-leziznet-v1",
        "generated_at_utc": generated_utc,
        "staging_csv_sha256": staging_sha256,
        "ordered_classes": ordered_classes,
        "reserve_counts_by_class": reserve_counts_by_class or {},
        "collages": serializable_collages,
        "candidates": serializable_cands,
    }
    safe_blob = safe_json_for_html_script(payload)
    esc_utc = html.escape(generated_utc, quote=True)
    esc_sha = html.escape(staging_sha256[:16], quote=True)

    doc = f"""<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>NutriAI 4A.3 — LezizNet Türk Mutfağı OOD Hızlı İnceleme Aracı</title>
  <style>
    :root {{
      --bg:#0f172a; --panel:#1e293b; --panel2:#273549; --border:#334155;
      --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8;
      --ok:#22c55e; --bad:#ef4444; --warn:#f59e0b;
    }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }}
    header {{ position:sticky; top:0; z-index:40; background:rgba(15,23,42,0.96); border-bottom:1px solid var(--border); padding:12px 18px; }}
    .row {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; margin-bottom:8px; }}
    button, .file-lbl, select, input[type="text"] {{
      background:var(--panel); color:var(--text); border:1px solid var(--border);
      border-radius:6px; padding:6px 10px; font-size:0.82rem;
    }}
    button, .file-lbl {{ cursor:pointer; font-weight:600; }}
    button:hover, .file-lbl:hover {{ border-color:var(--accent); background:var(--panel2); }}
    .btn-primary {{ background:#0284c7; border-color:#0ea5e9; color:#fff; }}
    input[type="file"] {{ display:none; }}
    .chips {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:8px; }}
    .chip {{ background:var(--panel); border:1px solid var(--border); border-radius:5px; padding:4px 8px; font-size:0.75rem; }}
    .chip.met {{ border-color:var(--ok); color:#bbf7d0; }}
    .chip.low {{ border-color:var(--warn); }}
    main {{ max-width:1750px; margin:0 auto; padding:16px 18px 48px; }}
    .collage-box {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px 14px; margin-bottom:16px; }}
    .collage-links {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:6px; }}
    .collage-links a {{ color:var(--accent); font-size:0.8rem; text-decoration:none; border:1px solid var(--border); padding:4px 8px; border-radius:5px; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:14px; }}
    .card {{ background:var(--panel); border:2px solid var(--border); border-radius:9px; overflow:hidden; display:flex; flex-direction:column; }}
    .card.st-approved {{ border-color:var(--ok); }}
    .card.st-rejected {{ border-color:var(--bad); }}
    .card.st-uncertain_review {{ border-color:var(--warn); }}
    .chead {{ display:flex; justify-content:space-between; padding:7px 10px; background:var(--panel2); font-size:0.78rem; font-family:ui-monospace,Consolas,monospace; font-weight:700; }}
    .imgwrap {{ height:220px; background:#020617; display:flex; align-items:center; justify-content:center; padding:4px; }}
    .imgwrap img {{ max-width:100%; max-height:100%; object-fit:contain; }}
    .flagbar {{ background:rgba(245,158,11,0.18); color:#fde68a; padding:5px 10px; font-size:0.74rem; font-weight:600; }}
    .cbody {{ padding:8px 10px; font-size:0.76rem; flex:1; display:flex; flex-direction:column; gap:4px; }}
    .ctrls {{ padding:8px 10px; border-top:1px solid var(--border); display:flex; flex-direction:column; gap:6px; }}
    .btns {{ display:grid; grid-template-columns:1fr 1fr 1fr auto; gap:5px; }}
    .b-ok.active {{ background:var(--ok); color:#052e16; border-color:var(--ok); }}
    .b-bad.active {{ background:var(--bad); color:#fff; border-color:var(--bad); }}
    .b-warn.active {{ background:var(--warn); color:#451a03; border-color:var(--warn); }}
  </style>
</head>
<body>
  <header>
    <div class="row">
      <div>
        <strong>NutriAI 4A.3 — LezizNet Türk Mutfağı OOD Geliştirme İncelemesi (Sadece dev_cal + dev_val)</strong>
        <div style="font-size:0.76rem;color:var(--muted);">UTC: {esc_utc} · Staging SHA-256: <code>{esc_sha}…</code> · Bağımsız test_reserve adayları kilitlidir ve burada gösterilmez.</div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <label class="file-lbl" for="imp-file">Karar İçe Aktar (CSV/JSON)</label>
        <input type="file" id="imp-file" accept=".csv,.json">
        <button type="button" class="btn-primary" id="btn-exp-csv">CSV Dışa Aktar (leziznet_review_decisions.csv)</button>
        <button type="button" id="btn-exp-json">JSON Dışa Aktar</button>
      </div>
    </div>
    <div class="chips" id="class-chips"></div>
    <div class="row" style="justify-content:flex-start;">
      <select id="sel-class"></select>
      <select id="sel-split">
        <option value="ALL">Bölüm: Tümü (dev_cal + dev_val)</option>
        <option value="dev_cal">dev_cal (hedef 5/sınıf)</option>
        <option value="dev_val">dev_val (hedef 5/sınıf)</option>
      </select>
      <select id="sel-status">
        <option value="ALL">Durum: Tümü</option>
        <option value="pending_review">Bekleyen (pending_review)</option>
        <option value="approved">Onaylanan (approved)</option>
        <option value="rejected">Reddedilen (rejected)</option>
        <option value="uncertain_review">Belirsiz (uncertain_review)</option>
      </select>
      <button type="button" id="btn-low-margin">Öncelik: poğaça &amp; kokoreç</button>
      <label style="font-size:0.78rem;display:inline-flex;align-items:center;gap:5px;">
        <input type="checkbox" id="chk-class-bulk"> Seçili sınıfı inceledim
      </label>
      <button type="button" id="btn-approve-visible-pending" disabled>Gösterilen Bekleyenleri Onayla</button>
      <span id="lbl-count" style="margin-left:auto;font-size:0.78rem;color:var(--muted);"></span>
    </div>
  </header>
  <main>
    <div class="collage-box">
      <strong style="font-size:0.84rem;">Sınıf Bazlı Numaralandırılmış Kolajlar (&le;30 görsel/kolaj, görünür <code>record_id</code>, öncelik sırasıyla):</strong>
      <div class="collage-links" id="collage-links"></div>
    </div>
    <div class="grid" id="cards-grid"></div>
  </main>
  <script id="leziznet-data" type="application/json">{safe_blob}</script>
  <script>
    (function() {{
      "use strict";
      const VALID = ["pending_review", "approved", "rejected", "uncertain_review"];
      const REQ_COLS = ["record_id","food_name","target_split","review_status","review_reason","reviewer_note","rgb_sha256","updated_at"];
      const DATA = JSON.parse(document.getElementById("leziznet-data").textContent);
      const CANDS = DATA.candidates || [];
      const BY_ID = Object.create(null);
      const decisions = Object.create(null);
      const STORAGE_KEY = "nutriai_4a3_leziznet_dev_decisions";

      for (const c of CANDS) {{
        BY_ID[c.record_id] = c;
        decisions[c.record_id] = {{
          rgb_sha256: c.rgb_sha256,
          status: VALID.includes(c.review_status) ? c.review_status : "pending_review",
          reason: c.review_reason || "",
          note: c.reviewer_note || "",
          updated_at: c.reviewed_at_utc || ""
        }};
      }}

      function parseMs(ts) {{
        const ms = ts ? Date.parse(String(ts)) : NaN;
        return Number.isFinite(ms) ? ms : NaN;
      }}

      try {{
        const raw = localStorage.getItem(STORAGE_KEY);
        if (raw) {{
          const saved = JSON.parse(raw);
          for (const id of Object.keys(saved || {{}})) {{
            const c = BY_ID[id], s = saved[id];
            if (!c || !s || s.rgb_sha256 !== c.rgb_sha256 || !VALID.includes(s.status)) continue;
            const cur = decisions[id];
            if (cur.status !== "pending_review") {{
              if (s.status === "pending_review") continue;
              const sMs = parseMs(s.updated_at), cMs = parseMs(cur.updated_at);
              if (!Number.isFinite(sMs) || (Number.isFinite(cMs) && sMs <= cMs)) continue;
            }}
            decisions[id] = {{ rgb_sha256: c.rgb_sha256, status: s.status, reason: String(s.reason||""), note: String(s.note||""), updated_at: String(s.updated_at||"") }};
          }}
        }}
      }} catch (_) {{}}

      function saveLocal() {{ try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(decisions)); }} catch (_) {{}} }}
      function el(t, cls, txt) {{ const n = document.createElement(t); if (cls) n.className = cls; if (txt !== undefined) n.textContent = String(txt); return n; }}

      const colWrap = document.getElementById("collage-links");
      for (const col of (DATA.collages || [])) {{
        const a = document.createElement("a");
        a.href = col.html_collage_src;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = "[" + String(col.class_priority_rank).padStart(2, "0") + "] " + col.food_name + " (s." + col.page + ", " + col.image_count + " görsel)";
        colWrap.appendChild(a);
      }}

      const selClass = document.getElementById("sel-class");
      const selSplit = document.getElementById("sel-split");
      const selStatus = document.getElementById("sel-status");
      const chkBulk = document.getElementById("chk-class-bulk");
      const btnBulk = document.getElementById("btn-approve-visible-pending");
      let priorityPairOnly = false;

      selClass.appendChild(new Option("Sınıf: Tümü (" + CANDS.length + ")", "ALL"));
      for (const cls of DATA.ordered_classes) {{
        const resCnt = DATA.reserve_counts_by_class[cls];
        const suffix = (resCnt !== undefined) ? " [yedek:" + resCnt + "]" : "";
        selClass.appendChild(new Option(cls + suffix, cls));
      }}

      function getFiltered() {{
        return CANDS.filter(c => {{
          if (priorityPairOnly && c.food_name !== "poğaça" && c.food_name !== "kokoreç") return false;
          if (selClass.value !== "ALL" && c.food_name !== selClass.value) return false;
          if (selSplit.value !== "ALL" && c.target_split !== selSplit.value) return false;
          if (selStatus.value !== "ALL" && decisions[c.record_id].status !== selStatus.value) return false;
          return true;
        }});
      }}

      function renderChips() {{
        const wrap = document.getElementById("class-chips");
        wrap.textContent = "";
        for (const cls of DATA.ordered_classes) {{
          let ok = 0, pend = 0, rej = 0, unc = 0;
          for (const c of CANDS) {{
            if (c.food_name !== cls) continue;
            const st = decisions[c.record_id].status;
            if (st === "approved") ok++; else if (st === "rejected") rej++; else if (st === "uncertain_review") unc++; else pend++;
          }}
          const resCnt = DATA.reserve_counts_by_class[cls];
          const clsTag = "chip" + (ok >= 10 && pend === 0 ? " met" : ((cls === "poğaça" || cls === "kokoreç") ? " low" : ""));
          wrap.appendChild(el("div", clsTag, cls + ": " + ok + "/10 onay · " + pend + " bek · " + (rej + unc) + " ret/bel" + (resCnt !== undefined ? " (yedek:" + resCnt + ")" : "")));
        }}
      }}

      function renderGrid() {{
        const list = getFiltered();
        document.getElementById("lbl-count").textContent = "Gösterilen: " + list.length + " / " + CANDS.length;
        const grid = document.getElementById("cards-grid");
        grid.textContent = "";
        for (const c of list) {{
          const d = decisions[c.record_id];
          const card = el("article", "card st-" + d.status);
          const h = el("div", "chead");
          h.appendChild(el("span", "", c.record_id));
          h.appendChild(el("span", "", c.food_name + " · " + c.target_split));
          card.appendChild(h);
          const iw = el("div", "imgwrap");
          const im = document.createElement("img");
          im.loading = "lazy"; im.src = c.html_img_src; im.alt = c.record_id;
          iw.appendChild(im); card.appendChild(iw);
          if (c.attention_flags) card.appendChild(el("div", "flagbar", "İnceleme Notu: " + c.attention_flags));
          const b = el("div", "cbody");
          b.appendChild(el("div", "", "Başlık: " + (c.title || "—")));
          b.appendChild(el("div", "", "Fotoğrafçı: " + c.creator + " | Grup: " + c.group_id));
          b.appendChild(el("div", "", "Lisans: " + c.license + " | Kaynak: " + c.source + " | food_score: " + c.food_score));
          card.appendChild(b);

          const ctrls = el("div", "ctrls");
          const btns = el("div", "btns");
          const bOk = el("button", "b-ok" + (d.status === "approved" ? " active" : ""), "Onayla");
          const bBad = el("button", "b-bad" + (d.status === "rejected" ? " active" : ""), "Reddet");
          const bWarn = el("button", "b-warn" + (d.status === "uncertain_review" ? " active" : ""), "Belirsiz");
          const bRst = el("button", "", "↺");
          bOk.type = bBad.type = bWarn.type = bRst.type = "button";

          const inpReason = document.createElement("input");
          inpReason.type = "text"; inpReason.placeholder = "Gerekçe / not (isteğe bağlı)…";
          inpReason.value = d.note || d.reason || "";

          function setSt(ns) {{
            d.status = ns; d.updated_at = new Date().toISOString();
            saveLocal(); renderChips(); renderGrid();
          }}
          bOk.addEventListener("click", () => setSt("approved"));
          bBad.addEventListener("click", () => setSt("rejected"));
          bWarn.addEventListener("click", () => setSt("uncertain_review"));
          bRst.addEventListener("click", () => setSt("pending_review"));
          inpReason.addEventListener("input", () => {{ d.note = inpReason.value; d.updated_at = new Date().toISOString(); saveLocal(); }});

          btns.appendChild(bOk); btns.appendChild(bBad); btns.appendChild(bWarn); btns.appendChild(bRst);
          ctrls.appendChild(btns); ctrls.appendChild(inpReason);
          card.appendChild(ctrls);
          grid.appendChild(card);
        }}
      }}

      chkBulk.addEventListener("change", () => {{ btnBulk.disabled = !chkBulk.checked; }});
      btnBulk.addEventListener("click", () => {{
        if (!chkBulk.checked) return;
        const visPend = getFiltered().filter(c => decisions[c.record_id].status === "pending_review");
        if (!visPend.length) return;
        const now = new Date().toISOString();
        for (const c of visPend) {{ decisions[c.record_id].status = "approved"; decisions[c.record_id].updated_at = now; }}
        chkBulk.checked = false; btnBulk.disabled = true;
        saveLocal(); renderChips(); renderGrid();
      }});

      document.getElementById("btn-low-margin").addEventListener("click", () => {{
        priorityPairOnly = !priorityPairOnly;
        selClass.value = "ALL";
        renderGrid();
      }});
      selClass.addEventListener("change", () => {{ priorityPairOnly = false; chkBulk.checked = false; btnBulk.disabled = true; renderGrid(); }});
      selSplit.addEventListener("change", renderGrid);
      selStatus.addEventListener("change", renderGrid);

      function csvEsc(v) {{
        const s = String(v ?? "");
        return (s.includes(",") || s.includes('"') || s.includes("\\n")) ? '"' + s.replace(/"/g, '""') + '"' : s;
      }}
      function dl(name, mime, text) {{
        const blob = new Blob([text], {{ type: mime }});
        const u = URL.createObjectURL(blob);
        const a = document.createElement("a"); a.href = u; a.download = name;
        document.body.appendChild(a); a.click(); document.body.removeChild(a);
      }}
      document.getElementById("btn-exp-csv").addEventListener("click", () => {{
        const lines = [REQ_COLS.join(",")];
        for (const c of CANDS) {{
          const d = decisions[c.record_id];
          lines.push([c.record_id, c.food_name, c.target_split, d.status, d.reason, d.note, c.rgb_sha256, d.updated_at].map(csvEsc).join(","));
        }}
        dl("leziznet_review_decisions.csv", "text/csv;charset=utf-8", lines.join("\\n") + "\\n");
      }});
      document.getElementById("btn-exp-json").addEventListener("click", () => {{
        const out = {{
          schema_version: DATA.schema_version,
          exported_at_utc: new Date().toISOString(),
          decisions: CANDS.map(c => ({{
            record_id: c.record_id, food_name: c.food_name, target_split: c.target_split,
            review_status: decisions[c.record_id].status, review_reason: decisions[c.record_id].reason,
            reviewer_note: decisions[c.record_id].note, rgb_sha256: c.rgb_sha256,
            updated_at: decisions[c.record_id].updated_at
          }}))
        }};
        dl("leziznet_review_decisions.json", "application/json;charset=utf-8", JSON.stringify(out, null, 2) + "\\n");
      }});

      renderChips();
      renderGrid();
    }})();
  </script>
</body>
</html>
"""
    atomic_write_bytes(output_html, doc.encode("utf-8"))
    return output_html


def generate_review_pack_from_staging(
    staging_csv: Path = DEFAULT_DEV_STAGING_CSV,
    *,
    data_dir: Path = DATA_DIR,
    collages_dir: Path = DEFAULT_COLLAGES_DIR,
    output_html: Path = DEFAULT_REVIEW_HTML,
    reserve_counts_by_class: dict[str, int] | None = None,
    only_collage_classes: set[str] | None = None,
) -> dict[str, Any]:
    candidates = load_dev_staging_for_review(staging_csv, data_dir=data_dir)
    staging_sha = hashlib.sha256(staging_csv.read_bytes()).hexdigest()
    collages = build_class_collages(
        candidates,
        collages_dir=collages_dir,
        max_per_collage=MAX_IMAGES_PER_COLLAGE,
        reserve_counts_by_class=reserve_counts_by_class,
        only_classes=only_collage_classes,
    )
    if only_collage_classes is not None:
        # HTML bağlantıları için tüm mevcut kolajları da listele
        all_collages = build_class_collages(
            candidates,
            collages_dir=collages_dir,
            max_per_collage=MAX_IMAGES_PER_COLLAGE,
            reserve_counts_by_class=reserve_counts_by_class,
            only_classes=None,
        )
    else:
        all_collages = collages
    html_path = build_leziznet_review_html(
        candidates,
        collages=all_collages,
        staging_sha256=staging_sha,
        output_html=output_html,
        reserve_counts_by_class=reserve_counts_by_class,
    )
    return {
        "dev_candidate_count": len(candidates),
        "collage_count": len(all_collages),
        "collages": all_collages,
        "review_html": str(html_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="NutriAI 4A.3 — LezizNet Numaralandırılmış Kolaj ve İnceleme Paketi Üreticisi"
    )
    parser.add_argument("--staging-csv", type=Path, default=DEFAULT_DEV_STAGING_CSV)
    parser.add_argument("--collages-dir", type=Path, default=DEFAULT_COLLAGES_DIR)
    parser.add_argument("--output-html", type=Path, default=DEFAULT_REVIEW_HTML)
    args = parser.parse_args()

    res = generate_review_pack_from_staging(
        args.staging_csv,
        collages_dir=args.collages_dir,
        output_html=args.output_html,
    )
    print(
        f"LezizNet inceleme paketi hazırlandı: {res['dev_candidate_count']} geliştirme adayı, "
        f"{res['collage_count']} kolaj, HTML={res['review_html']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
