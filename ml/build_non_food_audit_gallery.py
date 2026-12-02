#!/usr/bin/env python3
"""
NutriAI — Alt Aşama 4A.2.1: Çevrimdışı (Offline) HTML İnsan Doğrulama Galerisi Üreticisi
=======================================================================================
`ml/data/hybrid_calibration/non_food_staging.csv` dosyasındaki yemek dışı aday görselleri
okuyarak %100 çevrimdışı çalışan, XSS-güvenli, kırpmasız (`object-fit: contain`) ve
çok turlu karar koruma destekli `ml/outputs/non_food_audit/non_food_review.html` denetim
arayüzünü oluşturur.

Güvenlik ve Tasarım İlkeleri:
  - Dört durum desteği: `pending_review`, `approved`, `rejected`, `uncertain_review`
    durumlarının tamamını destekler; doğrulanmış mevcut kararları, nedenleri, notları ve
    zaman damgalarını korur. Hiçbir görsel otomatik olarak `approved` yapılmaz.
  - Sadece bekleyenleri inceleme: Tek tıkla yalnızca yeni/bekleyen (`pending_review`)
    adayları filtreleme ve aynı zamanda tüm geçmiş kararları denetleyebilme desteği sunar.
  - Katı (All-or-Nothing) İçe Aktarma Doğrulaması: Hem CSV hem JSON karar dosyası içe
    aktarımında `record_id`, `rgb_sha256`, `category`, `subcategory`, `review_status` ve
    benzersizlik kontrollerini TÜM satırlar üzerinde doğrular; tek bir satır bile geçersizse
    kısmi aktarım yapmaz. Eski karar dosyalarının daha yeni kararları sessizce ezmesini engeller.
  - Güvenli `localStorage` Koruması: Kayıtları hem `record_id` hem `rgb_sha256` hem de
    ISO-8601 zaman damgasıyla doğrular; farklı bir görsele ait veya staging kararından daha
    eski tarayıcı önbellek kayıtlarının mevcut kararları ezmesini önler.
  - Sıfır dış bağımlılık ve XSS koruması: Harici CDN/JS/CSS/font içermez; `innerHTML`
    kullanılmaz; JSON verisi `<`, `>`, `&`, U+2028, U+2029 kaçışlarıyla gömülür.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

from prepare_non_food_dataset import (
    CATEGORIES_ORDER,
    DECEPTIVE_SUBCATEGORIES,
    FORBIDDEN_FINAL_FILES,
    VALID_REVIEW_STATUSES,
    apply_decisions_to_staging_rows,
    parse_and_validate_decisions_file,
)

ML_DIR = Path(__file__).resolve().parent
DATA_DIR = ML_DIR / "data"
OUTPUTS_DIR = ML_DIR / "outputs"

STAGING_CSV = DATA_DIR / "hybrid_calibration" / "non_food_staging.csv"
COLLECTION_REPORT_JSON = OUTPUTS_DIR / "non_food_collection_report.json"
AUDIT_DIR = OUTPUTS_DIR / "non_food_audit"
OUTPUT_HTML = AUDIT_DIR / "non_food_review.html"

CATEGORY_LABELS_TR = {
    "animals": "Hayvanlar (animals)",
    "people": "İnsan / Uzak-Arkadan Plan (people)",
    "everyday_objects": "Günlük Nesneler (everyday_objects)",
    "kitchen_objects": "Boş Mutfak Nesneleri (kitchen_objects)",
    "nature_landscape": "Doğa & Manzara (nature_landscape)",
    "deceptive_non_food": "Yanıltıcı Yemek Dışı (deceptive_non_food)",
    "food5k_non_food": "EPFL Food-5K Binary Non-Food (ClassID=0)",
}

CATEGORY_HINTS_TR = {
    "animals": "Kontrol: Hedef hayvan görselin belirgin konusu olmalı; yem/mama/av veya arka planda insan yiyeceği-içeceği bulunmamalı.",
    "people": "Kontrol: Yakın plan tanınabilir yüz ve çocuk görseli OLMAMALI; yetişkin insan belirgin olmalı (nokta kadar uzak saf manzara olmamalı); yiyecek-içecek bulunmamalı.",
    "everyday_objects": "Kontrol: Masa/ekran/arka planda meyve, kupa içi içecek, atıştırmalık veya gıda paketi olmamalı; çizim/broşür olmamalı.",
    "kitchen_objects": "Kontrol: Tabak, kase, tencere, çatal-kaşık, bardak ve tezgâh tamamen BOŞ ve TEMİZ olmalı; sos/kırıntı kalıntısı, litografi veya reklam broşürü olmamalı.",
    "nature_landscape": "Kontrol: İnsan/spor etkinliği baskın olmamalı; meyve ağacı, yenebilir mantar/meyve veya piknik sahnesi bulunmamalı.",
    "deceptive_non_food": "Kontrol: Fiziksel olarak gerçek yemekten ayırt edilebilir olmalı (plastik/oyuncak yemek, yapay meyve-sebze, sayfa/fiyat görünür basılı menü, raster illüstrasyon). Çerçevesiz ekran görüntüsü, SVG ikonu ve kapalı opak ambalaj REDDEDİLMELİ.",
    "food5k_non_food": "Hızlı Denetim: Gerçek yiyecek/içecek (hatalı etiket), çocuk görseli, belirgin yakın yüz mahremiyeti sorunu veya uygunsuz içerik varsa Reddet (veya Belirsiz) seçin.",
}

REQUIRED_COLUMNS = {
    "record_id",
    "category",
    "subcategory",
    "expected_status",
    "calibration_split",
    "source_dataset",
    "source_split",
    "original_id",
    "source_url",
    "download_url",
    "title",
    "license",
    "license_url",
    "attribution",
    "author_key",
    "width",
    "height",
    "image_path",
    "original_sha256",
    "rgb_sha256",
    "phash_64",
    "dhash_64",
    "review_status",
}

SAFE_REL_IMAGE_RE = re.compile(r"^non_food_images/[A-Za-z0-9._-]+\.png$")
SAFE_FOOD5K_REL_IMAGE_RE = re.compile(r"^food5k_non_food/(?:training|validation)/0_\d+\.jpg$")


def safe_http_url(url: str) -> str:
    cleaned = (url or "").strip()
    if cleaned.startswith(("https://", "http://")):
        if any(ch in cleaned for ch in ('"', "'", "<", ">", "\r", "\n", "\t", " ")):
            return ""
        return cleaned
    return ""


def safe_json_for_html_script(data: Any) -> str:
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def load_staging_candidates(
    staging_csv: Path,
    *,
    output_html_dir: Path = AUDIT_DIR,
    data_dir: Path = DATA_DIR,
    gallery_mode: str = "wikimedia",
    decisions_csv: Path | None = None,
    allow_decision_override: bool = False,
) -> list[dict[str, Any]]:
    if gallery_mode not in ("wikimedia", "food5k"):
        raise ValueError(f"Geçersiz gallery_mode: {gallery_mode!r}")
    if not staging_csv.exists():
        raise FileNotFoundError(f"Staging CSV bulunamadı: {staging_csv}")

    with open(staging_csv, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("Staging CSV başlık satırı boş.")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Staging CSV zorunlu sütunları eksik: {sorted(missing)}")
        raw_rows = [dict(r) for r in reader]

    if decisions_csv is not None:
        if gallery_mode == "food5k":
            from prepare_food5k_non_food import parse_and_validate_food5k_decisions_file
            parsed_decs = parse_and_validate_food5k_decisions_file(decisions_csv)
        else:
            parsed_decs = parse_and_validate_decisions_file(decisions_csv)
        raw_rows, _ = apply_decisions_to_staging_rows(
            raw_rows,
            parsed_decs,
            allow_override=allow_decision_override,
        )

    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    img_path_re = SAFE_FOOD5K_REL_IMAGE_RE if gallery_mode == "food5k" else SAFE_REL_IMAGE_RE

    for idx, row in enumerate(raw_rows, start=1):
        rec_id = (row.get("record_id") or "").strip()
        if not rec_id or rec_id in seen_ids:
            raise ValueError(f"Satır {idx}: geçersiz veya tekrarlanan record_id={rec_id!r}")
        seen_ids.add(rec_id)

        rel_img_str = (row.get("image_path") or "").strip().replace("\\", "/")
        if not img_path_re.match(rel_img_str):
            raise ValueError(f"Satır {idx} ({rec_id}): güvenli olmayan image_path={rel_img_str!r}")

        abs_img_path = data_dir / rel_img_str
        if not abs_img_path.is_file():
            raise FileNotFoundError(f"Satır {idx} ({rec_id}): görsel dosyası bulunamadı: {abs_img_path}")

        rel_from_html = os.path.relpath(abs_img_path, start=output_html_dir).replace("\\", "/")

        rev_status = (row.get("review_status") or "").strip()
        if rev_status not in VALID_REVIEW_STATUSES:
            raise ValueError(
                f"Satır {idx} ({rec_id}): geçersiz review_status={rev_status!r}; "
                f"izin verilenler: {sorted(VALID_REVIEW_STATUSES)}"
            )

        cal_split = (row.get("calibration_split") or "").strip()
        if cal_split != "":
            raise ValueError(
                f"Satır {idx} ({rec_id}): Alt Aşama 4A.2.1'de calibration_split boş ('') "
                f"olmalıdır, bulunan: {cal_split!r}"
            )

        candidates.append(
            {
                "record_id": rec_id,
                "category": (row.get("category") or "").strip(),
                "subcategory": (row.get("subcategory") or "").strip(),
                "expected_status": (row.get("expected_status") or "").strip(),
                "source_dataset": (row.get("source_dataset") or "").strip(),
                "source_split": (row.get("source_split") or "").strip(),
                "original_id": (row.get("original_id") or "").strip(),
                "source_url": safe_http_url(row.get("source_url") or ""),
                "download_url": safe_http_url(row.get("download_url") or ""),
                "title": (row.get("title") or "").strip(),
                "license": (row.get("license") or "").strip(),
                "license_url": safe_http_url(row.get("license_url") or ""),
                "author_name": (row.get("author_name") or "").strip(),
                "uploader_user": (row.get("uploader_user") or "").strip(),
                "attribution": (row.get("attribution") or "").strip(),
                "author_key": (row.get("author_key") or "").strip(),
                "source_mime": (row.get("source_mime") or "").strip(),
                "reuse_restrictions": (row.get("reuse_restrictions") or "").strip(),
                "width": int(row.get("width") or 0),
                "height": int(row.get("height") or 0),
                "image_path": rel_img_str,
                "html_img_src": rel_from_html,
                "rgb_sha256": (row.get("rgb_sha256") or "").strip().lower(),
                "phash_64": (row.get("phash_64") or "").strip(),
                "dhash_64": (row.get("dhash_64") or "").strip(),
                "source_verification_status": (row.get("source_verification_status") or "").strip(),
                "food_absence_label_state": (row.get("food_absence_label_state") or "").strip(),
                "applied_transforms": (row.get("applied_transforms") or "").strip(),
                "scene_group_key": (row.get("scene_group_key") or "").strip(),
                "near_dup_warning": (row.get("near_dup_warning") or "").strip(),
                "review_status": rev_status,
                "review_reason": (row.get("review_reason") or "").strip(),
                "reviewer_note": (row.get("reviewer_note") or "").strip(),
                "reviewed_at_utc": (row.get("reviewed_at_utc") or "").strip(),
            }
        )

    return candidates


def build_html_document(
    candidates: list[dict[str, Any]],
    staging_sha256: str,
    report_meta: dict[str, Any],
    *,
    gallery_mode: str = "wikimedia",
) -> str:
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    is_food5k = gallery_mode == "food5k"
    payload = {
        "schema_version": "4A.2.1-v2",
        "gallery_mode": gallery_mode,
        "generated_at_utc": generated_utc,
        "staging_csv_sha256": staging_sha256,
        "total_candidates": len(candidates),
        "target_approved_total": 240,
        "target_approved_per_category": 240 if is_food5k else 40,
        "target_approved_per_deceptive_sub": 10,
        "categories_order": ["food5k_non_food"] if is_food5k else CATEGORIES_ORDER,
        "deceptive_subcategories": [] if is_food5k else DECEPTIVE_SUBCATEGORIES,
        "category_labels_tr": CATEGORY_LABELS_TR,
        "category_hints_tr": CATEGORY_HINTS_TR,
        "export_csv_filename": "food5k_review_decisions.csv" if is_food5k else "non_food_review_decisions.csv",
        "export_json_filename": "food5k_review_decisions.json" if is_food5k else "non_food_review_decisions.json",
        "report_summary": {
            "disk_mb": (report_meta.get("disk_usage") or {}).get(
                "non_food_total_mb",
                (report_meta.get("disk_usage") or {}).get("combined_non_food_mb"),
            ),
            "suspicious_pair_count": (
                report_meta.get("hash_and_near_duplicate_scope") or {}
            ).get("suspicious_near_duplicate_pair_count", 0),
        },
        "candidates": candidates,
    }

    safe_json_blob = safe_json_for_html_script(payload)
    escaped_gen_utc = html.escape(generated_utc, quote=True)
    escaped_sha_short = html.escape(staging_sha256[:16], quote=True)
    export_csv_btn_text = (
        "CSV Dışa Aktar (food5k_review_decisions.csv)"
        if is_food5k
        else "CSV Dışa Aktar (non_food_review_decisions.csv)"
    )
    food5k_bulk_js = ""
    if is_food5k:
        food5k_bulk_js = """
      if (DATA.gallery_mode === "food5k") {
        const chkBulk = document.getElementById("chk-confirm-bulk-audit");
        const btnBulk = document.getElementById("btn-bulk-approve-remaining");
        if (chkBulk && btnBulk) {
          chkBulk.addEventListener("change", () => {
            btnBulk.disabled = !chkBulk.checked;
          });
          btnBulk.addEventListener("click", () => {
            if (!chkBulk.checked) return;
            const pendingIds = CANDIDATES
              .map(c => c.record_id)
              .filter(id => decisions[id].status === "pending_review");
            if (pendingIds.length === 0) {
              alert("Onaylanacak bekleyen (pending_review) kayıt bulunmuyor.");
              return;
            }
            if (!window.confirm(
              "Görsel incelemenizi tamamladığınızı onaylayarak kalan " + pendingIds.length +
              " bekleyen adayı 'approved' olarak işaretlemek istiyor musunuz? (Reddedilen ve belirsiz kayıtlar korunacaktır.)"
            )) {
              return;
            }
            const nowIso = new Date().toISOString();
            for (const id of pendingIds) {
              decisions[id].status = "approved";
              decisions[id].updated_at = nowIso;
            }
            bulkAuditConfirmed = true;
            saveToLocalStorage();
            renderStatsAndQuotas();
            renderGrid();
          });
        }
      }"""

    bulk_bar_html = ""
    if is_food5k:
        bulk_bar_html = """
    <div id="food5k-bulk-bar" style="margin-top:10px;padding:8px 12px;border:1px solid var(--accent);border-radius:6px;background:rgba(2,132,199,0.12);display:flex;flex-wrap:wrap;gap:10px;align-items:center;">
      <strong style="font-size:0.8rem;color:var(--accent);">Food-5K İstisna Tabanlı Hızlı Denetim:</strong>
      <label class="checkbox-inline" style="color:var(--text);">
        <input type="checkbox" id="chk-confirm-bulk-audit">
        Tüm bekleyen görselleri incelediğimi; yemek, mahremiyet veya çocuk içeren uygunsuz örnekleri Reddet/Belirsiz olarak ayırdığımı onaylıyorum.
      </label>
      <button type="button" id="btn-bulk-approve-remaining" disabled>Kalan Bekleyenleri Onayla (pending → approved)</button>
    </div>"""

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>NutriAI 4A.2.1 — Yemek Dışı (Non-Food) İnsan Doğrulama Galerisi</title>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-alt: #273549;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --ok-bg: rgba(34, 197, 94, 0.16);
      --bad: #ef4444;
      --bad-bg: rgba(239, 68, 68, 0.16);
      --warn: #f59e0b;
      --warn-bg: rgba(245, 158, 11, 0.18);
      --pending: #64748b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}

    .sticky-header {{
      position: sticky;
      top: 0;
      z-index: 50;
      background: rgba(15, 23, 42, 0.96);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
      backdrop-filter: blur(6px);
    }}
    .top-row {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 10px;
    }}
    .title-block h1 {{
      margin: 0;
      font-size: 1.15rem;
      font-weight: 700;
    }}
    .title-block .sub {{
      font-size: 0.8rem;
      color: var(--muted);
    }}
    .action-btns {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }}
    button, .file-label {{
      cursor: pointer;
      border: 1px solid var(--border);
      background: var(--panel);
      color: var(--text);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 0.82rem;
      font-weight: 600;
      transition: background 0.15s, border-color 0.15s;
    }}
    button:hover, .file-label:hover {{
      background: var(--panel-alt);
      border-color: var(--accent);
    }}
    .btn-primary {{
      background: #0284c7;
      border-color: #0ea5e9;
      color: #fff;
    }}
    .btn-primary:hover {{ background: #0369a1; }}
    input[type="file"] {{ display: none; }}

    .stats-strip {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 8px;
      margin-bottom: 10px;
    }}
    .stat-pill {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 0.78rem;
    }}
    .stat-pill .k {{ color: var(--muted); display: block; font-size: 0.72rem; }}
    .stat-pill .v {{ font-weight: 700; font-size: 0.92rem; }}
    .v-ok {{ color: var(--ok); }}
    .v-bad {{ color: var(--bad); }}
    .v-warn {{ color: var(--warn); }}
    .v-accent {{ color: var(--accent); }}

    .quota-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 10px;
    }}
    .quota-chip {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 4px 8px;
      font-size: 0.74rem;
    }}
    .quota-chip.met {{
      border-color: var(--ok);
      background: var(--ok-bg);
    }}

    .filters-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }}
    select, input[type="text"] {{
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 9px;
      font-size: 0.82rem;
    }}
    .checkbox-inline {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 0.8rem;
      color: var(--accent);
      cursor: pointer;
    }}
    .checkbox-inline.warn {{ color: var(--warn); }}

    .container {{
      padding: 18px 20px 48px;
      max-width: 1800px;
      margin: 0 auto;
    }}
    .guide-banner {{
      background: var(--panel);
      border-left: 4px solid var(--accent);
      border-radius: 6px;
      padding: 10px 14px;
      margin-bottom: 16px;
      font-size: 0.83rem;
      color: #cbd5e1;
    }}
    .cards-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
      gap: 16px;
    }}
    .card {{
      background: var(--panel);
      border: 2px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }}
    .card.status-approved {{ border-color: var(--ok); }}
    .card.status-rejected {{ border-color: var(--bad); }}
    .card.status-uncertain_review {{ border-color: var(--warn); }}

    .card-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 8px 12px;
      background: var(--panel-alt);
      font-size: 0.78rem;
      border-bottom: 1px solid var(--border);
    }}
    .rec-id {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-weight: 700; }}
    .badge {{
      padding: 2px 7px;
      border-radius: 4px;
      font-size: 0.72rem;
      font-weight: 700;
    }}
    .badge-pending_review {{ background: #334155; color: #e2e8f0; }}
    .badge-approved {{ background: var(--ok-bg); color: var(--ok); border: 1px solid var(--ok); }}
    .badge-rejected {{ background: var(--bad-bg); color: var(--bad); border: 1px solid var(--bad); }}
    .badge-uncertain_review {{ background: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn); }}

    .img-stage {{
      width: 100%;
      height: 260px;
      background: #020617;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 6px;
      cursor: zoom-in;
      border-bottom: 1px solid var(--border);
      position: relative;
    }}
    .img-stage img {{
      max-width: 100%;
      max-height: 100%;
      width: auto;
      height: auto;
      object-fit: contain;
      display: block;
    }}
    .zoom-hint {{
      position: absolute;
      right: 8px;
      bottom: 6px;
      background: rgba(15, 23, 42, 0.82);
      color: var(--muted);
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 0.68rem;
      pointer-events: none;
    }}

    .dup-alert {{
      background: var(--warn-bg);
      border-bottom: 1px solid var(--warn);
      color: #fde68a;
      padding: 6px 10px;
      font-size: 0.76rem;
      font-weight: 600;
    }}

    .card-body {{
      padding: 10px 12px;
      font-size: 0.78rem;
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .cat-line {{
      font-weight: 700;
      color: var(--accent);
    }}
    .hint-box {{
      font-size: 0.73rem;
      color: #cbd5e1;
      background: rgba(15, 23, 42, 0.55);
      padding: 5px 8px;
      border-radius: 5px;
      border: 1px solid #334155;
    }}
    .meta-table {{
      display: grid;
      grid-template-columns: 96px 1fr;
      gap: 3px 8px;
      font-size: 0.74rem;
      word-break: break-word;
    }}
    .meta-table .mk {{ color: var(--muted); }}

    .review-controls {{
      padding: 10px 12px;
      border-top: 1px solid var(--border);
      background: rgba(15, 23, 42, 0.45);
      display: flex;
      flex-direction: column;
      gap: 7px;
    }}
    .decision-row {{
      display: grid;
      grid-template-columns: 1fr 1fr 1fr auto;
      gap: 6px;
    }}
    .btn-approve.active {{ background: var(--ok); border-color: var(--ok); color: #052e16; }}
    .btn-reject.active {{ background: var(--bad); border-color: var(--bad); color: #fff; }}
    .btn-uncertain.active {{ background: var(--warn); border-color: var(--warn); color: #451a03; }}

    .reason-warning {{
      color: var(--warn);
      font-size: 0.72rem;
      display: none;
    }}
    .reason-warning.visible {{ display: block; }}

    .empty-msg {{
      text-align: center;
      padding: 48px;
      color: var(--muted);
      font-size: 1rem;
    }}

    .modal-backdrop {{
      position: fixed;
      inset: 0;
      background: rgba(2, 6, 23, 0.92);
      z-index: 200;
      display: none;
      flex-direction: column;
      padding: 16px;
    }}
    .modal-backdrop.open {{ display: flex; }}
    .modal-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      color: var(--text);
      padding-bottom: 10px;
      font-size: 0.88rem;
    }}
    .modal-img-wrap {{
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 0;
    }}
    .modal-img-wrap img {{
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
    }}
  </style>
</head>
<body>
  <header class="sticky-header">
    <div class="top-row">
      <div class="title-block">
        <h1>NutriAI Alt Aşama 4A.2.1 — Yemek Dışı (Non-Food) İnsan Doğrulama Galerisi</h1>
        <div class="sub">
          Üretim (UTC): {escaped_gen_utc} · Staging SHA-256: <code>{escaped_sha_short}…</code> ·
          %100 Çevrimdışı &amp; Kırpmasız (<code>object-fit: contain</code>) · Katı Hash &amp; Karar Korumalı
        </div>
      </div>
      <div class="action-btns">
        <label class="file-label" for="import-file-input">Karar Dosyası İçe Aktar (CSV/JSON)</label>
        <input type="file" id="import-file-input" accept=".csv,.json">
        <button type="button" class="btn-primary" id="btn-export-csv">{export_csv_btn_text}</button>
        <button type="button" id="btn-export-json">JSON Dışa Aktar</button>
      </div>
    </div>

    <div class="stats-strip" id="overall-stats"></div>
    <div class="quota-strip" id="category-quotas"></div>

    <div class="filters-row">
      <select id="filter-category" aria-label="Kategori filtresi"></select>
      <select id="filter-subcategory" aria-label="Alt kategori filtresi"></select>
      <select id="filter-status" aria-label="İnceleme durumu filtresi">
        <option value="ALL">Durum: Tümü</option>
        <option value="pending_review">Yalnızca Yeni / Bekleyen (pending_review)</option>
        <option value="approved">Onaylanan (approved)</option>
        <option value="rejected">Reddedilen (rejected)</option>
        <option value="uncertain_review">Belirsiz (uncertain_review)</option>
      </select>
      <input type="text" id="filter-search" placeholder="ID, başlık, alt kategori veya yazar ara…">
      <label class="checkbox-inline">
        <input type="checkbox" id="filter-only-pending">
        Sadece Yeni/Bekleyenleri Göster
      </label>
      <label class="checkbox-inline warn">
        <input type="checkbox" id="filter-neardup">
        Yalnızca Şüpheli Yakın-Kopyalar
      </label>
      <span id="visible-count-label" style="font-size:0.8rem;color:var(--muted);margin-left:auto;"></span>
    </div>{bulk_bar_html}
  </header>

  <main class="container">
    <div class="guide-banner">
      <strong>İnceleme Kılavuzu (Nihai Hedef: 6 kategori × 40 = 240 onaylı görsel; yanıltıcı alt kategorilerde 4 × 10 = 40):</strong>
      Doğrulanmış önceki kararlarınız korunarak yüklenmiştir. Yalnızca yeni indirilen adayları incelemek için
      üstteki <strong>Sadece Yeni/Bekleyenleri Göster</strong> kutusunu işaretleyebilirsiniz. Karar dosyası içe aktarımında
      <code>record_id + rgb_sha256 + category + subcategory</code> tam eşleşmesi zorunludur; geçersiz dosyalar kısmen uygulanmaz.
    </div>
    <div class="cards-grid" id="cards-grid"></div>
  </main>

  <div class="modal-backdrop" id="lightbox-modal" role="dialog" aria-modal="true">
    <div class="modal-top">
      <div id="modal-caption"></div>
      <button type="button" id="modal-close-btn">Kapat (Esc)</button>
    </div>
    <div class="modal-img-wrap" id="modal-backdrop-click">
      <img id="modal-img" alt="">
    </div>
  </div>

  <script id="candidate-data" type="application/json">{safe_json_blob}</script>
  <script>
    (function () {{
      "use strict";

      const VALID_STATUSES = ["pending_review", "approved", "rejected", "uncertain_review"];
      const REQUIRED_IMPORT_COLS = [
        "record_id", "category", "subcategory", "review_status",
        "review_reason", "reviewer_note", "rgb_sha256", "updated_at"
      ];

      const rawJson = document.getElementById("candidate-data").textContent;
      const DATA = JSON.parse(rawJson);
      const CANDIDATES = DATA.candidates || [];
      const BY_ID = Object.create(null);
      for (const c of CANDIDATES) {{
        BY_ID[c.record_id] = c;
      }}

      const STORAGE_KEY = DATA.gallery_mode === "food5k"
        ? "nutriai_4a2_food5k_decisions"
        : "nutriai_4a21_v2_decisions";
      let bulkAuditConfirmed = false;

      const REASON_OPTIONS = [
        ["", "— Red / Belirsizlik Nedeni Seçin (İsteğe Bağlı) —"],
        ["gercek_yiyecek_icecek_var", "Gerçek yiyecek, içecek veya yemek kalıntısı görünüyor"],
        ["yuz_mahremiyet_uygunsuz", "Yakın plan / tanınabilir insan yüzü (mahremiyet)"],
        ["cocuk_gorseli", "Çocuk / reşit olmayan birey görseli"],
        ["cercevesiz_ekran_veya_belirsiz_baski", "Çerçevesiz ekran görüntüsü veya gerçek yemekten ayırt edilemeyen maket/baskı"],
        ["kapali_ambalaj_belirsiz", "İçeriği görünmeyen kapalı opak ambalaj"],
        ["filigran_kolaj_dusuk_kalite", "Litografi, reklam broşürü, kartpostal, kolaj, SVG veya düşük kalite"],
        ["lisans_veya_telif_supheli", "Lisans, atıf veya üçüncü taraf telif şüphesi"],
        ["yakin_kopya_benzer_sahne", "Yakın-kopya veya aynı sahneden tekrar"],
        ["kategori_uyumsuz", "Ana konu eksik veya kategori / alt kategori tanımına uymuyor"],
        ["diger", "Diğer (not alanında açıklayın)"]
      ];

      const STATUS_LABELS = {{
        pending_review: "Bekliyor",
        approved: "Onaylandı",
        rejected: "Reddedildi",
        uncertain_review: "Belirsiz"
      }};

      // Başlangıç kararlarını staging verisinden yükle
      const decisions = Object.create(null);
      for (const c of CANDIDATES) {{
        const st = VALID_STATUSES.includes(c.review_status) ? c.review_status : "pending_review";
        decisions[c.record_id] = {{
          rgb_sha256: c.rgb_sha256,
          status: st,
          reason: c.review_reason || "",
          note: c.reviewer_note || "",
          updated_at: c.reviewed_at_utc || ""
        }};
      }}

      function parseIsoMs(ts) {{
        if (!ts) return NaN;
        const ms = Date.parse(String(ts));
        return Number.isFinite(ms) ? ms : NaN;
      }}

      // Güvenli localStorage yüklemesi:
      // 1) rgb_sha256 eşleşmiyorsa (farklı görsel) ASLA uygulama.
      // 2) Staging'de zaten kesinleşmiş karar varsa ve localStorage kaydı daha eskiyse veya pending_review ise ASLA ezme.
      function loadFromLocalStorage() {{
        try {{
          const savedRaw = localStorage.getItem(STORAGE_KEY);
          if (!savedRaw) return;
          const parsed = JSON.parse(savedRaw);
          if (!parsed || typeof parsed !== "object") return;

          for (const recId of Object.keys(parsed)) {{
            const cand = BY_ID[recId];
            const item = parsed[recId];
            if (!cand || !item || typeof item !== "object") continue;

            const savedSha = String(item.rgb_sha256 || "").toLowerCase();
            if (!savedSha || savedSha !== cand.rgb_sha256) continue;

            const savedStatus = String(item.status || "");
            if (!VALID_STATUSES.includes(savedStatus)) continue;

            const curr = decisions[recId];
            const savedMs = parseIsoMs(item.updated_at);
            const currMs = parseIsoMs(curr.updated_at);

            if (curr.status !== "pending_review") {{
              if (savedStatus === "pending_review") continue;
              if (!Number.isFinite(savedMs)) continue;
              if (Number.isFinite(currMs) && savedMs <= currMs) continue;
            }}

            decisions[recId] = {{
              rgb_sha256: cand.rgb_sha256,
              status: savedStatus,
              reason: String(item.reason || ""),
              note: String(item.note || ""),
              updated_at: String(item.updated_at || "")
            }};
          }}
        }} catch (_) {{}}
      }}

      function saveToLocalStorage() {{
        try {{
          localStorage.setItem(STORAGE_KEY, JSON.stringify(decisions));
        }} catch (_) {{}}
      }}

      function el(tag, className, text) {{
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
      }}

      function createSafeExternalLink(url, labelText) {{
        const s = String(url || "").trim();
        if (s.startsWith("https://") || s.startsWith("http://")) {{
          const a = document.createElement("a");
          a.setAttribute("href", s);
          a.setAttribute("target", "_blank");
          a.setAttribute("rel", "noopener noreferrer");
          a.textContent = labelText;
          return a;
        }}
        return el("span", "", labelText);
      }}

      const selCategory = document.getElementById("filter-category");
      const selSubcategory = document.getElementById("filter-subcategory");
      const selStatus = document.getElementById("filter-status");
      const inpSearch = document.getElementById("filter-search");
      const chkOnlyPending = document.getElementById("filter-only-pending");
      const chkNeardup = document.getElementById("filter-neardup");
      const gridEl = document.getElementById("cards-grid");
      const statsEl = document.getElementById("overall-stats");
      const quotasEl = document.getElementById("category-quotas");
      const visibleCountLabel = document.getElementById("visible-count-label");

      function populateFilterSelects() {{
        selCategory.textContent = "";
        selCategory.appendChild(new Option("Kategori: Tümü (" + CANDIDATES.length + ")", "ALL"));
        for (const cat of DATA.categories_order) {{
          const cnt = CANDIDATES.filter(c => c.category === cat).length;
          const label = (DATA.category_labels_tr[cat] || cat) + " (" + cnt + ")";
          selCategory.appendChild(new Option(label, cat));
        }}
        refreshSubcategoryOptions();
      }}

      function refreshSubcategoryOptions() {{
        const chosenCat = selCategory.value;
        const prevSub = selSubcategory.value;
        const subs = Array.from(new Set(
          CANDIDATES
            .filter(c => chosenCat === "ALL" || c.category === chosenCat)
            .map(c => c.subcategory)
            .filter(Boolean)
        )).sort();

        selSubcategory.textContent = "";
        selSubcategory.appendChild(new Option("Alt Kategori: Tümü", "ALL"));
        for (const s of subs) {{
          selSubcategory.appendChild(new Option(s, s));
        }}
        if (subs.includes(prevSub)) {{
          selSubcategory.value = prevSub;
        }}
      }}

      function renderStatsAndQuotas() {{
        let cntApproved = 0, cntRejected = 0, cntUncertain = 0, cntPending = 0, cntDup = 0;
        const catCounts = Object.create(null);
        const decSubCounts = Object.create(null);

        for (const cat of DATA.categories_order) {{
          catCounts[cat] = {{ approved: 0, pending_review: 0, rejected: 0, uncertain_review: 0 }};
        }}
        for (const sub of DATA.deceptive_subcategories) {{
          decSubCounts[sub] = {{ approved: 0, pending_review: 0, rejected: 0, uncertain_review: 0 }};
        }}

        for (const c of CANDIDATES) {{
          const st = decisions[c.record_id].status;
          if (st === "approved") cntApproved++;
          else if (st === "rejected") cntRejected++;
          else if (st === "uncertain_review") cntUncertain++;
          else cntPending++;

          if (c.near_dup_warning && st !== "rejected") cntDup++;
          if (catCounts[c.category]) {{
            catCounts[c.category][st] = (catCounts[c.category][st] || 0) + 1;
          }}
          if (c.category === "deceptive_non_food" && decSubCounts[c.subcategory]) {{
            decSubCounts[c.subcategory][st] = (decSubCounts[c.subcategory][st] || 0) + 1;
          }}
        }}

        statsEl.textContent = "";
        const items = [
          ["Toplam Aday Havuzu", String(CANDIDATES.length), ""],
          ["Onaylanan (Hedef: 240)", cntApproved + " / 240", "v-ok"],
          ["Yeni / Bekleyen (pending)", String(cntPending), cntPending > 0 ? "v-accent" : ""],
          ["Reddedilen", String(cntRejected), "v-bad"],
          ["Belirsiz (uncertain)", String(cntUncertain), "v-warn"],
          ["Şüpheli Yakın-Kopya (Aktif)", String(cntDup), cntDup > 0 ? "v-warn" : ""]
        ];
        for (const [k, v, cls] of items) {{
          const pill = el("div", "stat-pill");
          pill.appendChild(el("span", "k", k));
          pill.appendChild(el("span", "v " + cls, v));
          statsEl.appendChild(pill);
        }}

        quotasEl.textContent = "";
        if (DATA.gallery_mode === "food5k") {{
          for (const sp of [["training", "dev_cal", 120], ["validation", "dev_val", 120]]) {{
            const [spName, roleName, targetCnt] = sp;
            let okS = 0, pendS = 0, rejS = 0, uncS = 0;
            for (const c of CANDIDATES) {{
              if (c.source_split !== spName) continue;
              const st = decisions[c.record_id].status;
              if (st === "approved") okS++;
              else if (st === "rejected") rejS++;
              else if (st === "uncertain_review") uncS++;
              else pendS++;
            }}
            const chip = el("div", "quota-chip" + (okS >= targetCnt ? " met" : ""));
            chip.textContent = spName + " (" + roleName + "): " + okS + "/" + targetCnt +
              " onay · " + pendS + " bekleyen · " + rejS + " ret · " + uncS + " belirsiz";
            quotasEl.appendChild(chip);
          }}
        }} else {{
          for (const cat of DATA.categories_order) {{
            const cc = catCounts[cat];
            const chip = el("div", "quota-chip" + (cc.approved >= 40 ? " met" : ""));
            chip.textContent = cat + ": " + cc.approved + "/40 onay · " +
              cc.pending_review + " bekleyen · " + cc.rejected + " ret · " + cc.uncertain_review + " belirsiz";
            quotasEl.appendChild(chip);
          }}
          for (const sub of DATA.deceptive_subcategories) {{
            const sc = decSubCounts[sub];
            const chip = el("div", "quota-chip" + (sc.approved >= 10 ? " met" : ""));
            chip.textContent = "↳ " + sub + ": " + sc.approved + "/10 onay · " + sc.pending_review + " bekleyen";
            quotasEl.appendChild(chip);
          }}
        }}
      }}

      const modalEl = document.getElementById("lightbox-modal");
      const modalImg = document.getElementById("modal-img");
      const modalCaption = document.getElementById("modal-caption");
      document.getElementById("modal-close-btn").addEventListener("click", () => modalEl.classList.remove("open"));
      document.getElementById("modal-backdrop-click").addEventListener("click", (e) => {{
        if (e.target === e.currentTarget) modalEl.classList.remove("open");
      }});
      document.addEventListener("keydown", (e) => {{
        if (e.key === "Escape") modalEl.classList.remove("open");
      }});

      function openLightbox(c) {{
        modalImg.setAttribute("src", c.html_img_src);
        modalImg.setAttribute("alt", c.record_id);
        modalCaption.textContent = c.record_id + " — [" + c.category + " / " + c.subcategory + "] " +
          c.title + " (" + c.width + "×" + c.height + " px, " + c.license + ")";
        modalEl.classList.add("open");
      }}

      function updateCardVisualState(cardEl, badgeEl, btnMap, reasonWarnEl, recId) {{
        const st = decisions[recId].status;
        const rsn = decisions[recId].reason;
        cardEl.className = "card status-" + st;
        badgeEl.className = "badge badge-" + st;
        badgeEl.textContent = STATUS_LABELS[st] || st;

        btnMap.approved.classList.toggle("active", st === "approved");
        btnMap.rejected.classList.toggle("active", st === "rejected");
        btnMap.uncertain_review.classList.toggle("active", st === "uncertain_review");

        const needsReason = (st === "rejected" || st === "uncertain_review") && !rsn;
        reasonWarnEl.classList.toggle("visible", needsReason);
      }}

      function buildCard(c) {{
        const recId = c.record_id;
        const card = el("article", "card");

        const head = el("div", "card-head");
        head.appendChild(el("span", "rec-id", recId));
        const badge = el("span", "badge");
        head.appendChild(badge);
        card.appendChild(head);

        const stage = el("div", "img-stage");
        const img = document.createElement("img");
        img.setAttribute("loading", "lazy");
        img.setAttribute("src", c.html_img_src);
        img.setAttribute("alt", recId);
        stage.appendChild(img);
        stage.appendChild(el("span", "zoom-hint", "Tam Boyut (Tıkla)"));
        stage.addEventListener("click", () => openLightbox(c));
        card.appendChild(stage);

        if (c.near_dup_warning) {{
          card.appendChild(el("div", "dup-alert", "⚠ Şüpheli Yakın-Kopya Uyarısı: " + c.near_dup_warning));
        }}

        const body = el("div", "card-body");
        body.appendChild(el("div", "cat-line", c.category + " / " + c.subcategory));
        if (DATA.category_hints_tr[c.category]) {{
          body.appendChild(el("div", "hint-box", DATA.category_hints_tr[c.category]));
        }}

        const meta = el("div", "meta-table");
        const addMetaRow = (label, valueNodeOrText) => {{
          meta.appendChild(el("div", "mk", label));
          const vWrap = el("div", "mv");
          if (typeof valueNodeOrText === "string") {{
            vWrap.textContent = valueNodeOrText;
          }} else {{
            vWrap.appendChild(valueNodeOrText);
          }}
          meta.appendChild(vWrap);
        }};

        addMetaRow("Başlık:", c.title || "—");
        addMetaRow("Kaynak / MIME:", c.source_dataset + " · " + (c.source_mime || "—") + " (" + c.source_verification_status + ")");

        const linksSpan = el("span", "");
        linksSpan.appendChild(createSafeExternalLink(c.source_url, "Orijinal Sayfa ↗"));
        linksSpan.appendChild(el("span", "", " · "));
        linksSpan.appendChild(createSafeExternalLink(c.license_url, c.license || "Lisans"));
        addMetaRow("Lisans & Bağ:", linksSpan);

        addMetaRow("Eser Sahibi:", (c.author_name || "—") + " [" + c.author_key + "]");
        addMetaRow("Yükleyici:", c.uploader_user || "—");
        addMetaRow("Atıf & Koşul:", (c.attribution || "—") + (c.reuse_restrictions ? " · [" + c.reuse_restrictions + "]" : ""));
        addMetaRow("Boyut / Dön.:", c.width + "×" + c.height + " px · " + (c.applied_transforms || "none"));
        body.appendChild(meta);
        card.appendChild(body);

        const controls = el("div", "review-controls");
        const decRow = el("div", "decision-row");
        const btnApprove = el("button", "btn-approve", "Onayla");
        btnApprove.type = "button";
        const btnReject = el("button", "btn-reject", "Reddet");
        btnReject.type = "button";
        const btnUncertain = el("button", "btn-uncertain", "Belirsiz");
        btnUncertain.type = "button";
        const btnReset = el("button", "", "↺");
        btnReset.type = "button";
        btnReset.title = "Bekleyen (pending_review) durumuna sıfırla";

        decRow.appendChild(btnApprove);
        decRow.appendChild(btnReject);
        decRow.appendChild(btnUncertain);
        decRow.appendChild(btnReset);
        controls.appendChild(decRow);

        const selReason = document.createElement("select");
        for (const [val, txt] of REASON_OPTIONS) {{
          selReason.appendChild(new Option(txt, val));
        }}
        selReason.value = decisions[recId].reason || "";
        controls.appendChild(selReason);

        const reasonWarn = el("div", "reason-warning", "Öneri: Red veya belirsizlik nedenini listeden seçebilirsiniz.");
        controls.appendChild(reasonWarn);

        const inpNote = document.createElement("input");
        inpNote.type = "text";
        inpNote.placeholder = "İnceleme notu (isteğe bağlı)…";
        inpNote.value = decisions[recId].note || "";
        controls.appendChild(inpNote);

        const btnMap = {{
          approved: btnApprove,
          rejected: btnReject,
          uncertain_review: btnUncertain
        }};

        function setDecisionStatus(newStatus) {{
          decisions[recId].status = newStatus;
          decisions[recId].updated_at = new Date().toISOString();
          if (newStatus === "pending_review") {{
            decisions[recId].reason = "";
            selReason.value = "";
          }}
          saveToLocalStorage();
          updateCardVisualState(card, badge, btnMap, reasonWarn, recId);
          renderStatsAndQuotas();
          if (chkOnlyPending.checked || selStatus.value !== "ALL") {{
            renderGrid();
          }}
        }}

        btnApprove.addEventListener("click", () => setDecisionStatus("approved"));
        btnReject.addEventListener("click", () => setDecisionStatus("rejected"));
        btnUncertain.addEventListener("click", () => setDecisionStatus("uncertain_review"));
        btnReset.addEventListener("click", () => setDecisionStatus("pending_review"));

        selReason.addEventListener("change", () => {{
          decisions[recId].reason = selReason.value;
          decisions[recId].updated_at = new Date().toISOString();
          saveToLocalStorage();
          updateCardVisualState(card, badge, btnMap, reasonWarn, recId);
        }});

        inpNote.addEventListener("input", () => {{
          decisions[recId].note = inpNote.value;
          decisions[recId].updated_at = new Date().toISOString();
          saveToLocalStorage();
        }});

        updateCardVisualState(card, badge, btnMap, reasonWarn, recId);
        card.appendChild(controls);
        return card;
      }}

      function renderGrid() {{
        const catF = selCategory.value;
        const subF = selSubcategory.value;
        const stF = chkOnlyPending.checked ? "pending_review" : selStatus.value;
        const q = inpSearch.value.trim().toLowerCase();
        const onlyDup = chkNeardup.checked;

        const filtered = CANDIDATES.filter(c => {{
          if (catF !== "ALL" && c.category !== catF) return false;
          if (subF !== "ALL" && c.subcategory !== subF) return false;
          const st = decisions[c.record_id].status;
          if (stF !== "ALL" && st !== stF) return false;
          if (onlyDup && !c.near_dup_warning) return false;
          if (q) {{
            const hay = (
              c.record_id + " " + c.title + " " + c.subcategory + " " +
              c.author_name + " " + c.uploader_user + " " + c.original_id
            ).toLowerCase();
            if (!hay.includes(q)) return false;
          }}
          return true;
        }});

        visibleCountLabel.textContent = "Gösterilen: " + filtered.length + " / " + CANDIDATES.length;
        gridEl.textContent = "";
        if (filtered.length === 0) {{
          gridEl.appendChild(el("div", "empty-msg", "Seçili filtrelere uyan aday görsel bulunamadı."));
          return;
        }}
        const frag = document.createDocumentFragment();
        for (const c of filtered) {{
          frag.appendChild(buildCard(c));
        }}
        gridEl.appendChild(frag);
      }}

      function csvEscape(val) {{
        const s = String(val ?? "");
        if (s.includes(",") || s.includes('"') || s.includes("\\n") || s.includes("\\r")) {{
          return '"' + s.replace(/"/g, '""') + '"';
        }}
        return s;
      }}

      function triggerDownload(filename, mimeType, contentStr) {{
        const blob = new Blob([contentStr], {{ type: mimeType }});
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(() => URL.revokeObjectURL(url), 1500);
      }}

      document.getElementById("btn-export-csv").addEventListener("click", () => {{
        const header = [
          "record_id", "category", "subcategory", "review_status",
          "review_reason", "reviewer_note", "rgb_sha256", "updated_at"
        ];
        const lines = [header.join(",")];
        for (const c of CANDIDATES) {{
          const d = decisions[c.record_id];
          lines.push([
            c.record_id,
            c.category,
            c.subcategory,
            d.status,
            d.reason,
            d.note,
            c.rgb_sha256,
            d.updated_at
          ].map(csvEscape).join(","));
        }}
        triggerDownload(
          DATA.export_csv_filename || "non_food_review_decisions.csv",
          "text/csv;charset=utf-8",
          lines.join("\\n") + "\\n"
        );
      }});

      document.getElementById("btn-export-json").addEventListener("click", () => {{
        const out = {{
          schema_version: DATA.schema_version,
          gallery_mode: DATA.gallery_mode,
          bulk_audit_completed: bulkAuditConfirmed,
          exported_at_utc: new Date().toISOString(),
          staging_csv_sha256: DATA.staging_csv_sha256,
          decisions: CANDIDATES.map(c => ({{
            record_id: c.record_id,
            category: c.category,
            subcategory: c.subcategory,
            review_status: decisions[c.record_id].status,
            review_reason: decisions[c.record_id].reason,
            reviewer_note: decisions[c.record_id].note,
            rgb_sha256: c.rgb_sha256,
            updated_at: decisions[c.record_id].updated_at
          }}))
        }};
        triggerDownload(
          DATA.export_json_filename || "non_food_review_decisions.json",
          "application/json;charset=utf-8",
          JSON.stringify(out, null, 2) + "\\n"
        );
      }});
{food5k_bulk_js}

      function parseCsvLine(line) {{
        const out = [];
        let cur = "";
        let inQuotes = false;
        for (let i = 0; i < line.length; i++) {{
          const ch = line[i];
          if (inQuotes) {{
            if (ch === '"' && line[i + 1] === '"') {{
              cur += '"';
              i++;
            }} else if (ch === '"') {{
              inQuotes = false;
            }} else {{
              cur += ch;
            }}
          }} else {{
            if (ch === '"') inQuotes = true;
            else if (ch === ",") {{ out.push(cur); cur = ""; }}
            else cur += ch;
          }}
        }}
        if (inQuotes) throw new Error("Kapatılmamış çift tırnak içeren bozuk CSV satırı.");
        out.push(cur);
        return out;
      }}

      // ATOMİK (ALL-OR-NOTHING) KARAR İÇE AKTARMA DOĞRULAYICISI:
      // Tek bir satır bile hatalıysa hiçbir kararı uygulamadan hata fırlatır.
      function validateAndStageImportRecords(rawRecords) {{
        if (!Array.isArray(rawRecords) || rawRecords.length === 0) {{
          throw new Error("Karar dosyası boş veya geçersiz formatta.");
        }}
        const seenIds = new Set();
        const seenShas = new Set();
        const stagedUpdates = [];
        const conflicts = [];

        for (let idx = 0; idx < rawRecords.length; idx++) {{
          const item = rawRecords[idx];
          const rowNum = idx + 1;
          if (!item || typeof item !== "object") {{
            throw new Error("Satır " + rowNum + ": geçersiz kayıt nesnesi.");
          }}
          for (const reqCol of REQUIRED_IMPORT_COLS) {{
            if (!(reqCol in item)) {{
              throw new Error("Satır " + rowNum + ": zorunlu sütun eksik: " + reqCol);
            }}
          }}

          const id = String(item.record_id || "").trim();
          const cat = String(item.category || "").trim();
          const sub = String(item.subcategory || "").trim();
          const st = String(item.review_status || "").trim();
          const rsn = String(item.review_reason || "").trim();
          const nt = String(item.reviewer_note || "").trim();
          const sha = String(item.rgb_sha256 || "").trim().toLowerCase();
          const upd = String(item.updated_at || "").trim();

          if (!id) throw new Error("Satır " + rowNum + ": record_id boş.");
          if (seenIds.has(id)) throw new Error("Mükerrer record_id tespit edildi: " + id);
          seenIds.add(id);

          if (!/^[0-9a-f]{{64}}$/.test(sha)) {{
            throw new Error("Satır " + rowNum + " (" + id + "): geçersiz rgb_sha256 formatı.");
          }}
          if (seenShas.has(sha)) {{
            throw new Error("Mükerrer rgb_sha256 tespit edildi: " + sha);
          }}
          seenShas.add(sha);

          const cand = BY_ID[id];
          if (!cand) {{
            throw new Error("Bilinmeyen record_id: " + id);
          }}
          if (cand.rgb_sha256 !== sha) {{
            throw new Error("SHA-256 uyuşmazlığı (" + id + "): görsel özeti eşleşmiyor!");
          }}
          if (cand.category !== cat || cand.subcategory !== sub) {{
            throw new Error("Kategori/alt kategori uyuşmazlığı (" + id + "): beklenen " + cand.category + "/" + cand.subcategory);
          }}
          if (!VALID_STATUSES.includes(st)) {{
            throw new Error("Geçersiz review_status (" + id + "): " + st);
          }}
          if (upd && !Number.isFinite(parseIsoMs(upd))) {{
            throw new Error("Geçersiz ISO-8601 zaman damgası (" + id + "): " + upd);
          }}

          const curr = decisions[id];
          const sameDecision = (curr.status === st && curr.reason === rsn && curr.note === nt);
          if (!sameDecision && curr.status !== "pending_review") {{
            const currMs = parseIsoMs(curr.updated_at);
            const newMs = parseIsoMs(upd);
            const isStale = Number.isFinite(currMs) && (!Number.isFinite(newMs) || newMs <= currMs);
            conflicts.push({{ id: id, from: curr.status, to: st, isStale: isStale }});
          }}

          stagedUpdates.push({{ id: id, status: st, reason: rsn, note: nt, updated_at: upd }});
        }}

        return {{ stagedUpdates: stagedUpdates, conflicts: conflicts }};
      }}

      document.getElementById("import-file-input").addEventListener("change", (ev) => {{
        const file = ev.target.files && ev.target.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {{
          try {{
            const text = String(reader.result || "");
            let rawRecords = [];
            if (file.name.toLowerCase().endsWith(".json")) {{
              const obj = JSON.parse(text);
              rawRecords = Array.isArray(obj) ? obj : (obj && Array.isArray(obj.decisions) ? obj.decisions : null);
              if (!rawRecords) throw new Error("JSON dosyasında 'decisions' dizisi bulunamadı.");
            }} else {{
              const lines = text.replace(/\\r\\n/g, "\\n").split("\\n").filter(line => line.length > 0);
              if (lines.length < 2) throw new Error("CSV dosyasında veri satırı bulunamadı.");
              const cols = parseCsvLine(lines[0]);
              for (const reqCol of REQUIRED_IMPORT_COLS) {{
                if (!cols.includes(reqCol)) {{
                  throw new Error("CSV başlığında zorunlu sütun eksik: " + reqCol);
                }}
              }}
              for (let r = 1; r < lines.length; r++) {{
                const vals = parseCsvLine(lines[r]);
                if (vals.length !== cols.length) {{
                  throw new Error("CSV satır " + r + ": sütun sayısı başlıkla uyuşmuyor.");
                }}
                const recObj = Object.create(null);
                for (let cIdx = 0; cIdx < cols.length; cIdx++) {{
                  recObj[cols[cIdx]] = vals[cIdx];
                }}
                rawRecords.push(recObj);
              }}
            }}

            const result = validateAndStageImportRecords(rawRecords);
            if (result.conflicts.length > 0) {{
              const staleCnt = result.conflicts.filter(x => x.isStale).length;
              const msg = result.conflicts.length + " kayıtta mevcut kararlarla çelişki (" +
                staleCnt + " tanesi daha eski zaman damgalı) tespit edildi. " +
                "Mevcut kararların üzerine yazmak istediğinize emin misiniz?";
              if (!window.confirm(msg)) {{
                alert("İçe aktarma iptal edildi; hiçbir mevcut karar değiştirilmedi.");
                ev.target.value = "";
                return;
              }}
            }}

            // Tüm satırlar doğrulandıktan sonra atomik olarak uygula
            for (const u of result.stagedUpdates) {{
              decisions[u.id] = {{
                rgb_sha256: BY_ID[u.id].rgb_sha256,
                status: u.status,
                reason: u.reason,
                note: u.note,
                updated_at: u.updated_at
              }};
            }}
            saveToLocalStorage();
            renderStatsAndQuotas();
            renderGrid();
            alert(result.stagedUpdates.length + " aday kararı tam doğrulamayla içe aktarıldı.");
          }} catch (err) {{
            alert("Karar dosyası reddedildi (hiçbir kayıt değiştirilmedi):\\n" + (err && err.message ? err.message : String(err)));
          }}
          ev.target.value = "";
        }};
        reader.readAsText(file, "utf-8");
      }});

      selCategory.addEventListener("change", () => {{
        refreshSubcategoryOptions();
        renderGrid();
      }});
      selSubcategory.addEventListener("change", renderGrid);
      selStatus.addEventListener("change", () => {{
        if (selStatus.value !== "pending_review") chkOnlyPending.checked = false;
        renderGrid();
      }});
      chkOnlyPending.addEventListener("change", () => {{
        if (chkOnlyPending.checked) selStatus.value = "pending_review";
        else if (selStatus.value === "pending_review") selStatus.value = "ALL";
        renderGrid();
      }});
      inpSearch.addEventListener("input", renderGrid);
      chkNeardup.addEventListener("change", renderGrid);

      loadFromLocalStorage();
      populateFilterSelects();
      renderStatsAndQuotas();
      renderGrid();
    }})();
  </script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="NutriAI Alt Aşama 4A.2.1 — Çevrimdışı HTML İnsan Doğrulama Galerisi Üreticisi"
    )
    parser.add_argument(
        "--staging-csv",
        type=Path,
        default=STAGING_CSV,
        help="Girdi staging CSV yolu (varsayılan: ml/data/hybrid_calibration/non_food_staging.csv)",
    )
    parser.add_argument(
        "--decisions-csv",
        type=Path,
        default=None,
        help="İsteğe bağlı salt okunur karar dosyası (staging değiştirilmeden galeriye yansıtmak için)",
    )
    parser.add_argument(
        "--allow-decision-override",
        action="store_true",
        help="Çelişen kararların üzerine yazılmasına açık onay verir.",
    )
    parser.add_argument(
        "--gallery-mode",
        choices=("wikimedia", "food5k"),
        default="wikimedia",
        help="Galeri kipi: varsayılan 'wikimedia' (mevcut davranış korunur) veya 'food5k' (istisna tabanlı hızlı toplu inceleme etkin).",
    )
    parser.add_argument(
        "--output-html",
        type=Path,
        default=OUTPUT_HTML,
        help="Çıktı HTML yolu (varsayılan: ml/outputs/non_food_audit/non_food_review.html)",
    )
    args = parser.parse_args()

    for forbidden in FORBIDDEN_FINAL_FILES:
        if forbidden.exists():
            raise RuntimeError(f"Yasaklı nihai dosya tespit edildi: {forbidden}")

    args.output_html.parent.mkdir(parents=True, exist_ok=True)
    staging_bytes = args.staging_csv.read_bytes()
    staging_sha256 = hashlib.sha256(staging_bytes).hexdigest()

    candidates = load_staging_candidates(
        args.staging_csv,
        output_html_dir=args.output_html.parent,
        gallery_mode=args.gallery_mode,
        decisions_csv=args.decisions_csv,
        allow_decision_override=args.allow_decision_override,
    )

    report_meta: dict[str, Any] = {}
    default_report_json = (
        OUTPUTS_DIR / "food5k_non_food_report.json"
        if args.gallery_mode == "food5k"
        else COLLECTION_REPORT_JSON
    )
    if default_report_json.is_file():
        report_meta = json.loads(default_report_json.read_text(encoding="utf-8"))

    html_text = build_html_document(
        candidates,
        staging_sha256,
        report_meta,
        gallery_mode=args.gallery_mode,
    )

    tmp_path = args.output_html.with_suffix(".html.tmp")
    tmp_path.write_text(html_text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, args.output_html)

    cat_counts = Counter(c["category"] for c in candidates)
    st_counts = Counter(c["review_status"] for c in candidates)
    print(f"HTML doğrulama galerisi oluşturuldu: {args.output_html}")
    print(f"  • Toplam aday kartı : {len(candidates)}")
    print(f"  • Durum dağılımı    : {dict(sorted(st_counts.items()))}")
    print(f"  • Kategori dağılımı : {dict(sorted(cat_counts.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
