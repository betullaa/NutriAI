#!/usr/bin/env python3
"""
NutriAI — Doğrulama Kümesi (ID) Manuel Kalite Denetim Galerisi
==============================================================
Bu script, dört bilinen yemek sınıfına ait 230 adet doğrulama (ID) görselini
'ml/data/clean_eval.csv' ve 'ml/outputs/ood_predictions.csv' dosyalarından okur;
Hugging Face 'yunusserhat/TurkishFoods-15' veri setinin yalnızca 'eval' bölümünden
görselleri temin eder ve her kategori için yüksek çözünürlüklü, sayfalandırılmış
kalite denetim galerileri (audit gallery) üretir.

Temel Özellikler:
  1. Görseller kırpılmadan (contain / letterbox) tam çerçevesiyle sunulur; böylece
     kolajlar, uzak masa çekimleri, kenar filigranları ve kadraj kusurları
     kolayca incelenebilir.
  2. Modelin yanlış tahmin ettiği örnekler belirgin kırmızı çerçeve, koyu kırmızı
     kart arka planı ve uyarı rozetiyle hemen fark edilir.
  3. Her kartın altında Gerçek Etiket, Model Tahmini, Softmax Güven Skoru (%) ve
     original_index yer alır.
  4. Galeriler 'ml/outputs/id_quality_audit/' klasörüne kategori bazında ve
     sayfalandırılarak (örn. 'manti_page_1.png', 'manti_page_2.png') kaydedilir.
  5. Kesinlikle salt-okunur çalışır; veri setini, etiketleri veya CSV'leri değiştirmez.
  6. Yalnızca 'eval' bölümünü kullanır; 'test' bölümü kesinlikle yüklenmez.
"""

from collections import defaultdict
import csv
import io
import math
import os
from pathlib import Path
import sys

from datasets import Image as DatasetImage, load_dataset
from PIL import Image, ImageDraw, ImageFont

# ── Yapılandırma ve Sabitler ──────────────────────────────────────────────────

DATASET_NAME = "yunusserhat/TurkishFoods-15"
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "hf_cache"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

CLEAN_EVAL_CSV = DATA_DIR / "clean_eval.csv"
PREDICTIONS_CSV = OUTPUT_DIR / "ood_predictions.csv"
AUDIT_GALLERY_DIR = OUTPUT_DIR / "id_quality_audit"

# Bilinen dört sınıf sırası
KNOWN_CLASSES = ["biber_dolmasi", "borek", "manti", "yaprak_sarma"]

# Sayfa ve Izgara Yapılandırması
COLS = 4                  # Sayfa başına 4 sütun
ITEMS_PER_PAGE = 20       # Sayfa başına 20 görsel (5 satır x 4 sütun)
CARD_W = 320              # Kart genişliği
CARD_H = 390              # Kart yüksekliği
THUMB_W = 300             # Önizleme genişliği
THUMB_H = 240             # Önizleme yüksekliği (kırpmasız sığdırma)
CARD_PAD_X = 20           # Sütunlar arası boşluk
CARD_PAD_Y = 20           # Satırlar arası boşluk
HEADER_HEIGHT = 110       # Üst bilgi alanı yüksekliği
FOOTER_HEIGHT = 45        # Alt bilgi alanı yüksekliği

LINE = "─" * 60
DOUBLE_LINE = "═" * 60


# ── Görsel Okuma ve Boyutlandırma Fonksiyonları ───────────────────────────────


def _safe_load_pil(example: dict) -> Image.Image:
    """Hugging Face örneğindeki görseli (bytes, path veya Pillow) RGB olarak açar."""
    raw = example.get("image")
    if raw is None:
        raise ValueError("Örnekte 'image' alanı bulunamadı.")

    if isinstance(raw, Image.Image):
        return raw.convert("RGB")

    if isinstance(raw, dict):
        img_bytes = raw.get("bytes")
        if img_bytes:
            with Image.open(io.BytesIO(img_bytes)) as src_img:
                return src_img.convert("RGB")

        img_path = raw.get("path")
        if img_path and os.path.isfile(img_path):
            with Image.open(img_path) as src_img:
                return src_img.convert("RGB")

    raise ValueError(f"Desteklenmeyen veya okunamayan görsel formatı: {type(raw)}")


def make_contain_thumbnail(
    img: Image.Image,
    target_w: int = THUMB_W,
    target_h: int = THUMB_H,
    bg_color: tuple[int, int, int] = (15, 23, 42),
) -> Image.Image:
    """
    Görselin hiçbir kenarını kesmeden (contain / aspect-fit) hedef kutunun içine
    oranını koruyarak sığdırır ve ortalar.
    Böylece kolajlar, geniş çekimler veya uzak masalar eksiksiz denetlenebilir.
    """
    w, h = img.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (target_w, target_h), bg_color)

    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    thumb = Image.new("RGB", (target_w, target_h), bg_color)
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    thumb.paste(resized, (offset_x, offset_y))
    return thumb


# ── Font Yükleyici ────────────────────────────────────────────────────────────


def get_font(size: int = 14, bold: bool = False) -> ImageFont.ImageFont:
    """Sistem TrueType fontlarını güvenle yükler; bulunamazsa Pillow varsayılanına döner."""
    font_candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "calibri.ttf", "DejaVuSans.ttf"]
    )
    for name in font_candidates:
        try:
            return ImageFont.truetype(name, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


# ── Veri Yükleme ve Eşleştirme ───────────────────────────────────────────────


def load_clean_eval_records(eval_csv_path: Path) -> list[dict]:
    """clean_eval.csv dosyasını okur ve doğrular."""
    if not eval_csv_path.is_file():
        raise FileNotFoundError(f"❌ HATA: Doğrulama listesi bulunamadı:\n  -> {eval_csv_path}")

    records = []
    with open(eval_csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"original_index", "label", "sha256"}
        fieldnames = set(reader.fieldnames or [])

        if not required_cols.issubset(fieldnames):
            raise ValueError(
                f"❌ HATA: {eval_csv_path.name} dosyasında gerekli sütunlar eksik: {required_cols - fieldnames}"
            )

        for row_num, row in enumerate(reader, start=2):
            try:
                orig_idx = int(row["original_index"])
            except ValueError:
                raise ValueError(f"❌ HATA: {eval_csv_path.name} satır {row_num}: Geçersiz original_index.")

            label = row["label"].strip()
            records.append({
                "original_index": orig_idx,
                "label": label,
                "sha256": row["sha256"].strip(),
            })

    if not records:
        raise ValueError(f"❌ HATA: {eval_csv_path.name} dosyası boş!")

    return records


def load_predictions_map(predictions_csv_path: Path) -> dict[int, dict]:
    """ood_predictions.csv dosyasındaki ID tahminlerini original_index anahtarıyla haritalar."""
    if not predictions_csv_path.is_file():
        raise FileNotFoundError(
            f"❌ HATA: Tahmin dosyası bulunamadı:\n  -> {predictions_csv_path}\n"
            f"Lütfen önce 'ml/evaluate_ood.py' scriptini çalıştırarak tahminleri üretin."
        )

    preds_map = {}
    with open(predictions_csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("split", "").strip() != "ID":
                continue
            try:
                orig_idx = int(row["original_index"])
                softmax_score = float(row["max_softmax"])
            except (ValueError, KeyError):
                continue

            preds_map[orig_idx] = {
                "predicted_class": row["predicted_class"].strip(),
                "max_softmax": softmax_score,
                "true_label": row["true_label"].strip(),
            }

    return preds_map


# ── Kart Çizim Fonksiyonu ─────────────────────────────────────────────────────


def draw_sample_card(
    draw: ImageDraw.ImageDraw,
    base_img: Image.Image,
    thumb: Image.Image | None,
    item: dict,
    top_left: tuple[int, int],
    fonts: dict,
) -> None:
    """Tek bir doğrulama örneği kartını çizer. Hatalı tahminler kırmızı vurgulanır."""
    x, y = top_left
    true_label = item["label"]
    pred_class = item.get("predicted_class", "Bilinmiyor")
    max_softmax = item.get("max_softmax", 0.0)
    score_pct = max_softmax * 100.0
    orig_idx = item["original_index"]
    sha_short = item.get("sha256", "")[:8]

    is_error = (pred_class != "Bilinmiyor") and (pred_class != true_label)

    # 1. Kart Arka Planı ve Çerçevesi
    if is_error:
        card_bg = (45, 21, 30)         # Koyu şarap / bordo arka plan
        card_border = (239, 68, 68)     # Belirgin kırmızı çerçeve
        border_width = 3
    else:
        card_bg = (30, 41, 59)         # Koyu slate arka plan
        card_border = (51, 65, 85)     # Yumuşak çerçeve
        border_width = 1

    draw.rounded_rectangle(
        [x, y, x + CARD_W, y + CARD_H],
        radius=8,
        fill=card_bg,
        outline=card_border,
        width=border_width,
    )

    # 2. Önizleme Görseli
    img_x = x + 10
    img_y = y + 10
    if thumb is not None:
        base_img.paste(thumb, (img_x, img_y))
        draw.rectangle([img_x, img_y, img_x + THUMB_W, img_y + THUMB_H], outline=(71, 85, 105), width=1)
    else:
        # Görsel yüklenemediğinde hata kutusu
        draw.rectangle([img_x, img_y, img_x + THUMB_W, img_y + THUMB_H], fill=(51, 65, 85), outline=(239, 68, 68), width=2)
        draw.text((img_x + 80, img_y + 110), "Görsel Okunamadı", fill=(239, 68, 68), font=fonts["regular_12"])

    # 3. Durum Rozeti (Badge)
    badge_y = img_y + THUMB_H + 8
    badge_h = 22
    if is_error:
        badge_bg = (127, 29, 29)
        badge_border = (239, 68, 68)
        badge_text = "⚠ YANLIŞ TAHMİN (HATA)"
        badge_text_color = (254, 202, 202)
    else:
        badge_bg = (6, 78, 59)
        badge_border = (16, 185, 129)
        badge_text = "✓ DOĞRU TAHMİN"
        badge_text_color = (167, 243, 208)

    draw.rounded_rectangle(
        [x + 10, badge_y, x + CARD_W - 10, badge_y + badge_h],
        radius=4,
        fill=badge_bg,
        outline=badge_border,
        width=1,
    )
    draw.text((x + 16, badge_y + 3), badge_text, fill=badge_text_color, font=fonts["bold_11"])

    # 4. Detay Metinleri
    text_y = badge_y + badge_h + 8
    line_spacing = 17

    # Satır 1: Gerçek Sınıf
    draw.text((x + 12, text_y), "Gerçek :", fill=(148, 163, 184), font=fonts["bold_12"])
    draw.text((x + 75, text_y), f"{true_label}", fill=(56, 189, 248), font=fonts["bold_12"])

    # Satır 2: Model Tahmini
    pred_color = (248, 113, 113) if is_error else (226, 232, 240)
    draw.text((x + 12, text_y + line_spacing), "Tahmin :", fill=(148, 163, 184), font=fonts["bold_12"])
    draw.text((x + 75, text_y + line_spacing), f"{pred_class}", fill=pred_color, font=fonts["bold_12"])

    # Satır 3: Softmax Skoru
    draw.text((x + 12, text_y + line_spacing * 2), "Skor     :", fill=(148, 163, 184), font=fonts["bold_12"])
    draw.text((x + 75, text_y + line_spacing * 2), f"%{score_pct:.2f}", fill=(251, 191, 36), font=fonts["bold_12"])

    # Satır 4: İndeks & SHA
    idx_str = f"#{orig_idx} (sha: {sha_short})"
    draw.text((x + 12, text_y + line_spacing * 3), "İndeks :", fill=(148, 163, 184), font=fonts["regular_11"])
    draw.text((x + 75, text_y + line_spacing * 3), idx_str, fill=(203, 213, 225), font=fonts["regular_11"])


# ── Galeri Sayfası Oluşturma ──────────────────────────────────────────────────


def render_category_page(
    category: str,
    page_num: int,
    total_pages: int,
    page_items: list[dict],
    total_cat_items: int,
    hf_eval,
    output_path: Path,
    fonts: dict,
) -> int:
    """Tek bir kategori sayfasını yüksek çözünürlüklü PNG olarak çizer ve kaydeder."""
    num_items = len(page_items)
    num_rows = math.ceil(num_items / COLS)

    canvas_w = (COLS * CARD_W) + ((COLS + 1) * CARD_PAD_X)
    canvas_h = HEADER_HEIGHT + (num_rows * (CARD_H + CARD_PAD_Y)) + FOOTER_HEIGHT

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(15, 23, 42))
    draw = ImageDraw.Draw(canvas)

    # 1. Üst Bilgi Başlığı (Header)
    draw.rectangle([0, 0, canvas_w, HEADER_HEIGHT - 10], fill=(30, 41, 59))
    draw.line([(0, HEADER_HEIGHT - 10), (canvas_w, HEADER_HEIGHT - 10)], fill=(51, 65, 85), width=2)

    page_errors = sum(
        1 for it in page_items
        if it.get("predicted_class") != "Bilinmiyor" and it.get("predicted_class") != it["label"]
    )

    title_text = f"NutriAI — Doğrulama Kümesi Kalite Denetimi : {category.upper()}"
    draw.text((CARD_PAD_X + 8, 16), title_text, fill=(248, 250, 252), font=fonts["title_22"])

    start_idx_in_cat = (page_num - 1) * ITEMS_PER_PAGE + 1
    end_idx_in_cat = start_idx_in_cat + num_items - 1
    sub_text = (
        f"Sayfa {page_num}/{total_pages} | "
        f"Kategori İçi Örnekler: {start_idx_in_cat}–{end_idx_in_cat} / {total_cat_items} | "
        f"Bu Sayfadaki Yanlış Tahmin Sayısı: {page_errors}"
    )
    draw.text((CARD_PAD_X + 8, 54), sub_text, fill=(148, 163, 184), font=fonts["subtitle_13"])

    # 2. Kartları Yerleştir
    missing_count = 0
    start_y = HEADER_HEIGHT

    for i, item in enumerate(page_items):
        row_idx = i // COLS
        col_idx = i % COLS
        card_x = CARD_PAD_X + col_idx * (CARD_W + CARD_PAD_X)
        card_y = start_y + row_idx * (CARD_H + CARD_PAD_Y)

        orig_idx = item["original_index"]
        thumb = None
        try:
            example = hf_eval[orig_idx]
            pil_img = _safe_load_pil(example)
            try:
                thumb = make_contain_thumbnail(pil_img, THUMB_W, THUMB_H)
            finally:
                pil_img.close()
        except Exception as exc:
            print(f"    ⚠ Uyarı: İndeks {orig_idx} için görsel okunamadı: {exc}")
            missing_count += 1

        draw_sample_card(
            draw=draw,
            base_img=canvas,
            thumb=thumb,
            item=item,
            top_left=(card_x, card_y),
            fonts=fonts,
        )

    # 3. Alt Bilgi (Footer)
    footer_y = canvas_h - FOOTER_HEIGHT + 10
    draw.line([(0, footer_y - 8), (canvas_w, footer_y - 8)], fill=(30, 41, 59), width=1)
    footer_text = (
        f"NutriAI Denetim Sistemi | Kaynak: yunusserhat/TurkishFoods-15 (eval) | "
        f"Çıktı: {output_path.name} | İnceleme Kriterleri: Kolaj, Uzak Çekim, Hatalı Tür, Belirsiz Odak"
    )
    draw.text((CARD_PAD_X + 8, footer_y), footer_text, fill=(100, 116, 139), font=fonts["regular_11"])

    # Görseli kaydet
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)
    return missing_count


# ── Ana Denetim ve Galeri Üretim Akışı ─────────────────────────────────────────


def create_id_audit_galleries() -> None:
    """Tüm bilinen kategoriler için sayfalandırılmış denetim panolarını üretir."""
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — Doğrulama Kümesi (ID) Kalite Denetim Galerisi")
    print(DOUBLE_LINE)
    print(f"  Doğrulama Listesi : {CLEAN_EVAL_CSV}")
    print(f"  Tahmin Dosyası    : {PREDICTIONS_CSV}")
    print(f"  Çıktı Dizini      : {AUDIT_GALLERY_DIR}")
    print(f"  Veri Seti Bölümü  : {DATASET_NAME} (yalnızca eval)")
    print(f"  Sayfa Düzeni      : {COLS} sütun x {ITEMS_PER_PAGE // COLS} satır (Sayfa başına {ITEMS_PER_PAGE} görsel)")

    # 1. clean_eval.csv dosyasını oku
    print(f"\n{LINE}")
    print("  1) Doğrulama Listesi ve Tahminlerin Yüklenmesi")
    print(LINE)
    eval_records = load_clean_eval_records(CLEAN_EVAL_CSV)
    print(f"    ✓ clean_eval.csv yüklendi: {len(eval_records)} görsel kaydı.")

    # 2. ood_predictions.csv dosyasını oku ve eşleştir
    preds_map = load_predictions_map(PREDICTIONS_CSV)
    print(f"    ✓ ood_predictions.csv yüklendi: {len(preds_map)} ID tahmin kaydı eşleşti.")

    matched_count = 0
    for rec in eval_records:
        orig_idx = rec["original_index"]
        if orig_idx in preds_map:
            p = preds_map[orig_idx]
            rec["predicted_class"] = p["predicted_class"]
            rec["max_softmax"] = p["max_softmax"]
            matched_count += 1
        else:
            rec["predicted_class"] = "Bilinmiyor"
            rec["max_softmax"] = 0.0

    print(f"    ✓ Tahminlerle tam eşleşen örnek sayısı: {matched_count}/{len(eval_records)}")

    # 3. Kategorilere göre gruplandır ve original_index'e göre sırala
    grouped = defaultdict(list)
    for rec in eval_records:
        grouped[rec["label"]].append(rec)

    for cat in grouped:
        grouped[cat].sort(key=lambda x: x["original_index"])

    print(f"\n{LINE}")
    print("  2) Kategori Dağılımı ve Hata Sayıları")
    print(LINE)
    total_errors = 0
    for cat in KNOWN_CLASSES:
        items = grouped.get(cat, [])
        cat_errs = sum(1 for it in items if it.get("predicted_class") != cat)
        total_errors += cat_errs
        print(f"    • {cat:<15}: {len(items):>3} örnek ({cat_errs} yanlış tahmin)")
    print(f"    ────────────────────────────────────────────")
    print(f"    Toplam ID Örneği: {len(eval_records)} | Toplam Hata: {total_errors}")

    # 4. Hugging Face 'eval' bölümünü yükle
    print(f"\n{LINE}")
    print("  3) Hugging Face 'eval' Bölümünün Yüklenmesi")
    print(LINE)
    try:
        hf_eval = load_dataset(
            DATASET_NAME,
            split="eval",
            cache_dir=str(CACHE_DIR),
        ).cast_column("image", DatasetImage(decode=False))
    except Exception as exc:
        print(f"\n  ❌ 'eval' bölümü yüklenemedi: {exc}")
        sys.exit(1)

    print(f"    ✓ 'eval' bölümü yüklendi ({len(hf_eval):,} örnek).")
    print("    ✓ 'test' bölümü açılmadı / yüklenmedi.")

    # 5. Fontları hazırla
    fonts = {
        "title_22": get_font(22, bold=True),
        "subtitle_13": get_font(13, bold=False),
        "bold_12": get_font(12, bold=True),
        "regular_12": get_font(12, bold=False),
        "bold_11": get_font(11, bold=True),
        "regular_11": get_font(11, bold=False),
    }

    # 6. Galerileri oluştur ve kaydet
    print(f"\n{LINE}")
    print("  4) Kalite Denetim Galerilerinin Çizilmesi")
    print(LINE)

    AUDIT_GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    generated_pages = []
    total_missing = 0

    for cat in KNOWN_CLASSES:
        items = grouped.get(cat, [])
        if not items:
            continue

        num_pages = math.ceil(len(items) / ITEMS_PER_PAGE)
        print(f"    📂 {cat} galerisi oluşturuluyor ({len(items)} örnek, {num_pages} sayfa)...")

        for p in range(1, num_pages + 1):
            start_i = (p - 1) * ITEMS_PER_PAGE
            end_i = start_i + ITEMS_PER_PAGE
            page_items = items[start_i:end_i]

            page_filename = f"{cat}_page_{p}.png"
            page_path = AUDIT_GALLERY_DIR / page_filename

            missing = render_category_page(
                category=cat,
                page_num=p,
                total_pages=num_pages,
                page_items=page_items,
                total_cat_items=len(items),
                hf_eval=hf_eval,
                output_path=page_path,
                fonts=fonts,
            )
            total_missing += missing
            generated_pages.append(page_path)
            print(f"      -> Sayfa {p}/{num_pages}: {page_filename} ({len(page_items)} görsel)")

    print(f"\n{DOUBLE_LINE}")
    print(f"  ✓ Denetim Galerileri Başarıyla Üretildi: {len(generated_pages)} sayfa PNG")
    print(f"  Konum: {AUDIT_GALLERY_DIR}")
    if total_missing > 0:
        print(f"  ⚠ Toplam okunamayan görsel sayısı: {total_missing}")
    print(f"{DOUBLE_LINE}\n")


def main() -> None:
    create_id_audit_galleries()


if __name__ == "__main__":
    main()
