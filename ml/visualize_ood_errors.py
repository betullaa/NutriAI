#!/usr/bin/env python3
"""
NutriAI — OOD ve Sınıflandırma Hata Galerisi Görselleştirme Scripti
==================================================================
Bu script, 'ml/outputs/ood_predictions.csv' dosyasındaki değerlendirme sonuçlarını
kullanarak modelin en belirgin hata gruplarını görsel bir inceleme panosunda
(dashboard/gallery) birleştirir ve 'ml/outputs/ood_error_gallery.png' olarak kaydeder.

İncelenen Hata Grupları:
  1. En yüksek skorlu 10 adet Simit → Börek hatası (OOD Yanlış Kabul)
  2. En yüksek skorlu 5 adet Hamsi → Yaprak Sarma hatası (OOD Yanlış Kabul)
  3. Bilinen dört sınıftaki (ID) yanlış sınıflandırmaların tamamı (6 adet)
  4. Diğer OOD kategorilerinden en yüksek skorlu 10 hata (çeşitli kategoriler)

Her kart üzerinde:
  - Gerçek yemek adı (true_label)
  - Modelin tahmini (predicted_class)
  - Maksimum Softmax güven skoru (%)
  - Orijinal veri seti indeksi (original_index)

Sınırlar:
  - Yalnızca Hugging Face önbelleğindeki 'split="eval"' bölümü kullanılır ('test' açılmaz).
  - Orijinal veri setini veya tahmin dosyalarını değiştirmez.
"""

from collections import defaultdict
import csv
import io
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

PREDICTIONS_CSV = OUTPUT_DIR / "ood_predictions.csv"
GALLERY_PNG = OUTPUT_DIR / "ood_error_gallery.png"

# Kart ve Izgara Düzeni
COLS = 5
CARD_W = 230
CARD_H = 305
THUMB_SIZE = 210
CARD_PAD_X = 16
CARD_PAD_Y = 16
SECTION_PAD_Y = 24
HEADER_HEIGHT = 100
SECTION_TITLE_H = 46
BANNER_PAD_X = 20

LINE = "─" * 60
DOUBLE_LINE = "═" * 60


# ── Görsel Okuma Fonksiyonu ───────────────────────────────────────────────────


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


def make_thumbnail(img: Image.Image, size: int = THUMB_SIZE) -> Image.Image:
    """Görselin en-boy oranını koruyarak ortadan kırpılmış kare önizleme üretir."""
    w, h = img.size
    scale = max(size / w, size / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return resized.crop((left, top, left + size, top + size))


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


# ── Tahmin Dosyasını Okuma ve Hata Gruplarını Seçme ───────────────────────────


def load_predictions(csv_path: Path) -> list[dict]:
    """ood_predictions.csv dosyasını okur ve doğrular."""
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"❌ HATA: Tahmin dosyası bulunamadı:\n  -> {csv_path}\n"
            f"Lütfen önce 'ml/evaluate_ood.py' scriptini çalıştırarak tahminleri üretin."
        )

    records = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"original_index", "split", "true_label", "predicted_class", "max_softmax"}
        fieldnames = set(reader.fieldnames or [])

        if not required_cols.issubset(fieldnames):
            raise ValueError(
                f"❌ HATA: {csv_path.name} dosyasında gerekli sütunlar eksik: {required_cols - fieldnames}"
            )

        for row_num, row in enumerate(reader, start=2):
            try:
                orig_idx = int(row["original_index"])
                softmax_score = float(row["max_softmax"])
            except (ValueError, KeyError) as exc:
                raise ValueError(
                    f"❌ HATA: {csv_path.name} satır {row_num}: Sayısal dönüştürme hatası: {exc}"
                )

            records.append({
                "original_index": orig_idx,
                "split": row["split"].strip(),
                "true_label": row["true_label"].strip(),
                "predicted_class": row["predicted_class"].strip(),
                "max_softmax": softmax_score,
                "sha256": (row.get("sha256") or "").strip(),
            })

    if not records:
        raise ValueError(f"❌ HATA: {csv_path.name} dosyası boş!")

    return records


def select_diverse_other_ood_errors(records: list[dict], target_count: int = 10) -> list[dict]:
    """
    Simit ve Hamsi dışındaki OOD kategorilerinden en yüksek skorlu hataları seçer.
    Mümkün olduğunca çok farklı kategoriyi temsil etmek için önce her kategoriden
    en yüksek skorlu 1 örneği alır, ardından kalan yüksek skorlularla hedefe tamamlar.
    """
    candidates = [
        r for r in records
        if r["split"] == "OOD" and r["true_label"] not in {"simit", "hamsi"}
    ]
    candidates.sort(key=lambda x: x["max_softmax"], reverse=True)

    selected = []
    seen_categories = set()
    remaining = []

    # 1. Aşama: Her kategoriden en yüksek skorlu birer örnek seç
    for r in candidates:
        cat = r["true_label"]
        if cat not in seen_categories:
            seen_categories.add(cat)
            selected.append(r)
            if len(selected) == target_count:
                break
        else:
            remaining.append(r)

    # 2. Aşama: 10'a ulaşmadıysa kalan en yüksek skorlularla tamamla
    if len(selected) < target_count:
        for r in remaining:
            selected.append(r)
            if len(selected) == target_count:
                break

    selected.sort(key=lambda x: x["max_softmax"], reverse=True)
    return selected


def filter_error_groups(records: list[dict]) -> dict[str, list[dict]]:
    """Görselleştirilecek 4 ana hata grubunu seçer."""
    # 1) Simit -> Börek hataları
    simit_borek = [
        r for r in records
        if r["split"] == "OOD" and r["true_label"] == "simit" and r["predicted_class"] == "borek"
    ]
    simit_borek.sort(key=lambda x: x["max_softmax"], reverse=True)
    top_simit = simit_borek[:10]

    # 2) Hamsi -> Yaprak Sarma hataları
    hamsi_sarma = [
        r for r in records
        if r["split"] == "OOD" and r["true_label"] == "hamsi" and r["predicted_class"] == "yaprak_sarma"
    ]
    hamsi_sarma.sort(key=lambda x: x["max_softmax"], reverse=True)
    top_hamsi = hamsi_sarma[:5]

    # 3) Bilinen (ID) sınıflardaki yanlış tahminlerin tamamı
    id_errors = [
        r for r in records
        if r["split"] == "ID" and r["true_label"] != r["predicted_class"]
    ]
    id_errors.sort(key=lambda x: x["max_softmax"], reverse=True)

    # 4) Diğer OOD sınıflarından en yüksek skorlu 10 çeşitli hata
    diverse_other_ood = select_diverse_other_ood_errors(records, target_count=10)

    return {
        "group_1_simit_borek": top_simit,
        "group_2_hamsi_sarma": top_hamsi,
        "group_3_id_errors": id_errors,
        "group_4_diverse_ood": diverse_other_ood,
    }


# ── Görsel Kart ve Pano Çizimi ────────────────────────────────────────────────


def draw_card(
    draw: ImageDraw.ImageDraw,
    base_img: Image.Image,
    thumb: Image.Image | None,
    record: dict,
    top_left: tuple[int, int],
    fonts: dict,
) -> None:
    """Tek bir hata örneği kartını ve açıklama etiketlerini çizer."""
    x, y = top_left

    # Kart arka planı ve çerçevesi (Modern koyu tema: Slate 800)
    card_bg = (30, 41, 59)
    card_border = (51, 65, 85)
    draw.rounded_rectangle([x, y, x + CARD_W, y + CARD_H], radius=8, fill=card_bg, outline=card_border, width=1)

    # Görsel yerleştirme
    img_x = x + 10
    img_y = y + 10
    if thumb is not None:
        base_img.paste(thumb, (img_x, img_y))
        draw.rectangle([img_x, img_y, img_x + THUMB_SIZE, img_y + THUMB_SIZE], outline=(71, 85, 105), width=1)
    else:
        # Görsel yüklenemediyse hata kutusu çiz
        draw.rectangle([img_x, img_y, img_x + THUMB_SIZE, img_y + THUMB_SIZE], fill=(51, 65, 85), outline=(239, 68, 68), width=2)
        draw.text((img_x + 35, img_y + 90), "Görsel Okunamadı", fill=(239, 68, 68), font=fonts["regular_12"])

    # Metin Alanı
    text_y = y + THUMB_SIZE + 18
    line_spacing = 17

    true_name = record["true_label"]
    pred_name = record["predicted_class"]
    score_pct = record["max_softmax"] * 100
    orig_idx = record["original_index"]
    split = record["split"]

    # Satır 1: Gerçek Sınıf (Turkuaz / Beyaz)
    draw.text((x + 12, text_y), "Gerçek :", fill=(148, 163, 184), font=fonts["bold_12"])
    draw.text((x + 72, text_y), f"{true_name[:14]}", fill=(56, 189, 248), font=fonts["bold_12"])

    # Satır 2: Modelin Tahmini (Kırmızı / Uyarı Rengi)
    draw.text((x + 12, text_y + line_spacing), "Tahmin :", fill=(148, 163, 184), font=fonts["bold_12"])
    draw.text((x + 72, text_y + line_spacing), f"{pred_name[:14]}", fill=(248, 113, 113), font=fonts["bold_12"])

    # Satır 3: Güven Skoru (Sarı)
    draw.text((x + 12, text_y + line_spacing * 2), "Skor     :", fill=(148, 163, 184), font=fonts["bold_12"])
    draw.text((x + 72, text_y + line_spacing * 2), f"%{score_pct:.2f}", fill=(251, 191, 36), font=fonts["bold_12"])

    # Satır 4: İndeks & Split Bilgisi (Gri)
    split_badge = f"[{split}] #{orig_idx}"
    draw.text((x + 12, text_y + line_spacing * 3), "İndeks :", fill=(148, 163, 184), font=fonts["regular_11"])
    draw.text((x + 72, text_y + line_spacing * 3), split_badge, fill=(203, 213, 225), font=fonts["regular_11"])


def render_error_gallery(
    error_groups: dict[str, list[dict]],
    hf_eval,
    output_path: Path,
) -> None:
    """Tüm bölümleri ve kartları içeren yüksek çözünürlüklü pano görselini oluşturur."""
    fonts = {
        "title_24": get_font(24, bold=True),
        "subtitle_13": get_font(13, bold=False),
        "section_16": get_font(16, bold=True),
        "bold_12": get_font(12, bold=True),
        "regular_12": get_font(12, bold=False),
        "regular_11": get_font(11, bold=False),
    }

    # Bölüm tanımları ve başlıkları
    sections = [
        {
            "id": "group_1_simit_borek",
            "title": "1. En Yüksek Skorlu Simit → Börek Hataları (OOD Yanlış Kabul — 10 Örnek)",
            "desc": "Model simit halkası ve susam dokusunu yüksek özgüvenle börek kategorisine atamaktadır.",
            "records": error_groups["group_1_simit_borek"],
        },
        {
            "id": "group_2_hamsi_sarma",
            "title": "2. En Yüksek Skorlu Hamsi → Yaprak Sarma Hataları (OOD Yanlış Kabul — 5 Örnek)",
            "desc": "Dizilmiş hamsilerin ince-uzun yapısı ve tava düzeni yaprak sarma ile karıştırılmaktadır.",
            "records": error_groups["group_2_hamsi_sarma"],
        },
        {
            "id": "group_3_id_errors",
            "title": "3. Bilinen Sınıflardaki (ID) Yanlış Sınıflandırmalar (6 Örnek)",
            "desc": "Modelin bildiği 4 sınıf arasında yanlış sınıflandırdığı tüm doğrulama örnekleri.",
            "records": error_groups["group_3_id_errors"],
        },
        {
            "id": "group_4_diverse_ood",
            "title": "4. Diğer OOD Kategorilerinden En Yüksek Skorlu Hatalar (10 Örnek)",
            "desc": "Simit ve hamsi dışındaki 9 farklı Türk yemeğinin aşırı özgüvenli yanlış kabul örnekleri.",
            "records": error_groups["group_4_diverse_ood"],
        },
    ]

    # Toplam yükseklik hesabı
    canvas_w = (COLS * CARD_W) + ((COLS + 1) * CARD_PAD_X)
    current_y = HEADER_HEIGHT

    section_layout = []
    for sec in sections:
        recs = sec["records"]
        num_rows = (len(recs) + COLS - 1) // COLS if recs else 0
        grid_h = num_rows * (CARD_H + CARD_PAD_Y)
        sec_total_h = SECTION_TITLE_H + grid_h + SECTION_PAD_Y
        section_layout.append((sec, current_y, num_rows))
        current_y += sec_total_h

    canvas_h = current_y + 40  # Alt boşluk

    # Ana tuval oluştur (Slate 900: #0F172A)
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(15, 23, 42))
    draw = ImageDraw.Draw(canvas)

    # ── Pano Başlığı ve Üst Bilgi ─────────────────────────────────────────────
    draw.rectangle([0, 0, canvas_w, HEADER_HEIGHT - 10], fill=(30, 41, 59))
    draw.text((CARD_PAD_X + 10, 18), "NutriAI — OOD ve Sınıflandırma Hata İnceleme Galerisi", fill=(248, 250, 252), font=fonts["title_24"])
    sub_desc = (
        "MobileNetV3-Small Baseline Model Değerlendirmesi | "
        "Kaynak: yunusserhat/TurkishFoods-15 (eval bölümü) | "
        "Toplam 31 Temsili Hata Örneği"
    )
    draw.text((CARD_PAD_X + 10, 56), sub_desc, fill=(148, 163, 184), font=fonts["subtitle_13"])
    draw.line([(0, HEADER_HEIGHT - 10), (canvas_w, HEADER_HEIGHT - 10)], fill=(51, 65, 85), width=2)

    # ── Bölümleri ve Kartları Çiz ─────────────────────────────────────────────
    missing_count = 0

    for sec, sec_y, num_rows in section_layout:
        recs = sec["records"]

        # Bölüm Başlığı Çubuğu
        banner_bg = (51, 65, 85)
        draw.rounded_rectangle(
            [CARD_PAD_X, sec_y, canvas_w - CARD_PAD_X, sec_y + SECTION_TITLE_H - 10],
            radius=6,
            fill=banner_bg,
        )
        draw.text((CARD_PAD_X + 14, sec_y + 6), sec["title"], fill=(255, 255, 255), font=fonts["section_16"])

        # Kartları yerleştir
        start_cards_y = sec_y + SECTION_TITLE_H
        for i, rec in enumerate(recs):
            row_idx = i // COLS
            col_idx = i % COLS
            card_x = CARD_PAD_X + col_idx * (CARD_W + CARD_PAD_X)
            card_y = start_cards_y + row_idx * (CARD_H + CARD_PAD_Y)

            # Orijinal görseli yükle
            orig_idx = rec["original_index"]
            thumb = None
            try:
                example = hf_eval[orig_idx]
                pil_img = _safe_load_pil(example)
                try:
                    thumb = make_thumbnail(pil_img, THUMB_SIZE)
                finally:
                    pil_img.close()
            except Exception as exc:
                print(f"  ⚠ Uyarı: İndeks {orig_idx} için görsel okunamadı: {exc}")
                missing_count += 1

            draw_card(
                draw=draw,
                base_img=canvas,
                thumb=thumb,
                record=rec,
                top_left=(card_x, card_y),
                fonts=fonts,
            )

    # Görseli kaydet
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)
    print(f"\n  ✓ Hata galerisi başarıyla oluşturuldu:")
    print(f"    -> {output_path} ({canvas_w}x{canvas_h} piksel)")
    if missing_count > 0:
        print(f"    ⚠ Toplam okunamayan görsel sayısı: {missing_count}")


# ── Giriş Noktası ────────────────────────────────────────────────────────────


def main() -> None:
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — OOD Hata Galerisi Görselleştirme")
    print(DOUBLE_LINE)
    print(f"  Tahmin Dosyası    : {PREDICTIONS_CSV}")
    print(f"  Hedef Çıktı       : {GALLERY_PNG}")
    print(f"  Veri Seti / Bölüm : {DATASET_NAME} (eval)")
    print("  Not               : 'test' bölümü açılmaz veya incelenmez.")

    # 1. Tahmin dosyasını oku
    print(f"\n{LINE}")
    print("  1) Tahmin Verilerinin Yüklenmesi ve Doğrulanması")
    print(LINE)
    records = load_predictions(PREDICTIONS_CSV)
    print(f"    ✓ Toplam tahmin satırı: {len(records):,}")

    # 2. Hata gruplarını filtrele
    print(f"\n{LINE}")
    print("  2) Hata Gruplarının Seçilmesi")
    print(LINE)
    error_groups = filter_error_groups(records)

    g1_cnt = len(error_groups["group_1_simit_borek"])
    g2_cnt = len(error_groups["group_2_hamsi_sarma"])
    g3_cnt = len(error_groups["group_3_id_errors"])
    g4_cnt = len(error_groups["group_4_diverse_ood"])

    print(f"    • Grup 1: Simit → Börek Hataları             : {g1_cnt} örnek")
    print(f"    • Grup 2: Hamsi → Yaprak Sarma Hataları      : {g2_cnt} örnek")
    print(f"    • Grup 3: Bilinen Sınıflardaki (ID) Hatalar  : {g3_cnt} örnek")
    print(f"    • Grup 4: Diğer OOD Kategorilerinden Hatalar : {g4_cnt} örnek")
    total_selected = g1_cnt + g2_cnt + g3_cnt + g4_cnt
    print(f"    ────────────────────────────────────────────")
    print(f"    Toplam Seçilen Görsel Sayısı                 : {total_selected} adet")

    # 3. Yalnızca 'eval' bölümünü Hugging Face önbelleğinden yükle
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

    # 4. Galeriyi oluştur ve kaydet
    print(f"\n{LINE}")
    print("  4) Görsel Panonun (Dashboard) Oluşturulması")
    print(LINE)
    render_error_gallery(
        error_groups=error_groups,
        hf_eval=hf_eval,
        output_path=GALLERY_PNG,
    )

    print(f"\n{DOUBLE_LINE}")
    print("  Görselleştirme İşlemi Hazır.")
    print(f"{DOUBLE_LINE}\n")


if __name__ == "__main__":
    main()
