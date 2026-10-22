"""
NutriAI — Veri Seti Denetim Betiği

Hugging Face'ten indirilen yunusserhat/TurkishFoods-15 veri setinin
seçilen dört kategorisini eğitim öncesinde inceler.

Kontroller:
  - Kategori başına fotoğraf sayısı (train / eval)
  - Görsel çözünürlük dağılımı ve çok küçük görseller
  - Okunamayan / bozuk görseller
  - SHA-256 ile birebir kopya tespiti (bölüm içi ve bölümler arası)

Kullanım:
  python audit_dataset.py
"""

import hashlib
import io
import os
import sys
from collections import defaultdict
from pathlib import Path

from datasets import Image as DatasetImage, load_dataset
from PIL import Image

# ── Yapılandırma ──────────────────────────────────────────────────────────────

DATASET_NAME = "yunusserhat/TurkishFoods-15"
CACHE_DIR = Path(__file__).resolve().parent / "data" / "hf_cache"

TARGET_CATEGORIES = {"biber_dolmasi", "borek", "manti", "yaprak_sarma"}

SPLITS_TO_AUDIT = ["train", "eval"]

# Bu eşiğin altındaki görseller "çok küçük" olarak raporlanır (piksel).
MIN_WIDTH = 64
MIN_HEIGHT = 64

LINE = "─" * 60


# ── Yardımcı fonksiyonlar ────────────────────────────────────────────────────


def _image_hash(img: Image.Image) -> str | None:
    """Görselin ham piksel verisinden SHA-256 özeti üretir.

    Dönüştürme veya kaydetme sırasında hata olursa None döner.
    """
    try:
        buf = io.BytesIO()
        # Tutarlı hash için görseli RGB'ye çevirip PNG olarak kaydediyoruz.
        img.convert("RGB").save(buf, format="PNG")
        return hashlib.sha256(buf.getvalue()).hexdigest()
    except Exception:
        return None


def _resolve_label(example: dict, label_names: list[str] | None) -> str:
    """Veri setindeki bir örnekten kategori adını çıkarır."""
    label = example.get("label")
    if label_names is not None and isinstance(label, int):
        return label_names[label]
    return str(label)


def _open_from_raw(raw: dict) -> Image.Image | None:
    """Ham bayt sözlüğünden veya dosya yolundan Pillow görseli açar."""
    # Öncelik 1: bytes alanı
    img_bytes = raw.get("bytes")
    if img_bytes:
        return Image.open(io.BytesIO(img_bytes))

    # Öncelik 2: path alanı
    img_path = raw.get("path")
    if img_path and os.path.isfile(img_path):
        return Image.open(img_path)

    return None


def _safe_open_image(example: dict) -> Image.Image | None:
    """Görseli güvenli şekilde açar, doğrular; bozuksa None döner.

    Veri seti decode=False modunda yüklendiğinde example["image"]
    {'bytes': b'...', 'path': '...'} formatında ham veri içerir.
    Önce bytes, yoksa path üzerinden Pillow ile kontrollü biçimde açar,
    bütünlüğünü doğrular ve piksel verisini yükler.
    Ara nesneler her durumda kapatılır.
    """
    raw = example.get("image")
    if raw is None:
        return None

    try:
        # ── 1) Görseli aç (bytes veya path) ──────────────────────────
        if isinstance(raw, dict):
            img = _open_from_raw(raw)
        elif isinstance(raw, Image.Image):
            img = raw
        else:
            return None

        if img is None:
            return None

        # ── 2) Bütünlük doğrulaması ──────────────────────────────────
        img.verify()
        img.close()  # verify() sonrası nesne artık kullanılamaz

        # ── 3) Yeniden aç ve piksel verisini yükle ───────────────────
        if isinstance(raw, dict):
            img = _open_from_raw(raw)
        elif isinstance(raw, Image.Image):
            img = raw
        else:
            return None

        if img is None:
            return None

        img.load()
        return img

    except Exception:
        return None


# ── Ana denetim fonksiyonu ───────────────────────────────────────────────────


def audit_split(
    dataset,
    split_name: str,
    label_names: list[str] | None,
) -> dict[str, str]:
    """
    Tek bir bölümü (train/eval) denetler.

    Returns:
        Bölüme ait SHA-256 → (split, indeks, kategori) eşlemeleri
        (bölümler arası kopya tespitinde kullanılır)
    """
    print(f"\n{'═' * 60}")
    print(f"  Bölüm: {split_name}  ({len(dataset):,} toplam örnek)")
    print("═" * 60)

    # Görsellerin otomatik decode edilmesini devre dışı bırak.
    # Böylece bozuk görseller erişim anında değil, bizim try/except
    # bloğumuzda yakalanır.
    dataset = dataset.cast_column("image", DatasetImage(decode=False))

    # Sayaçlar
    category_counts: dict[str, int] = defaultdict(int)
    small_images: dict[str, list[int]] = defaultdict(list)
    corrupt_count = 0
    hash_error_count = 0
    resolution_stats: dict[str, list[tuple[int, int]]] = defaultdict(list)
    hash_map: dict[str, list[tuple[str, int]]] = defaultdict(list)

    for idx, example in enumerate(dataset):
        label_str = _resolve_label(example, label_names)

        if label_str not in TARGET_CATEGORIES:
            continue

        category_counts[label_str] += 1

        img = _safe_open_image(example)
        if img is None:
            corrupt_count += 1
            continue

        try:
            w, h = img.size
            resolution_stats[label_str].append((w, h))

            if w < MIN_WIDTH or h < MIN_HEIGHT:
                small_images[label_str].append(idx)

            h_val = _image_hash(img)
            if h_val is None:
                hash_error_count += 1
                continue
            hash_map[h_val].append((split_name, idx))
        finally:
            img.close()

    # ── 1) Kategori sayıları ──────────────────────────────────────────────
    print(f"\n{LINE}")
    print("  Kategori Başına Fotoğraf Sayısı")
    print(LINE)
    total = 0
    for cat in sorted(TARGET_CATEGORIES):
        count = category_counts.get(cat, 0)
        total += count
        print(f"    {cat:<20s}  {count:>5,}")
    print(f"    {'TOPLAM':<20s}  {total:>5,}")

    # ── 2) Çözünürlük istatistikleri ─────────────────────────────────────
    print(f"\n{LINE}")
    print("  Çözünürlük Dağılımı  (en × boy)")
    print(LINE)
    for cat in sorted(TARGET_CATEGORIES):
        sizes = resolution_stats.get(cat, [])
        if not sizes:
            print(f"    {cat}: veri yok")
            continue
        widths = [s[0] for s in sizes]
        heights = [s[1] for s in sizes]
        print(
            f"    {cat}:\n"
            f"      En  → min: {min(widths):>5}  maks: {max(widths):>5}  "
            f"ort: {sum(widths) / len(widths):>7.1f}\n"
            f"      Boy → min: {min(heights):>5}  maks: {max(heights):>5}  "
            f"ort: {sum(heights) / len(heights):>7.1f}"
        )

    # ── 3) Çok küçük görseller ────────────────────────────────────────────
    print(f"\n{LINE}")
    print(f"  Çok Küçük Görseller  (< {MIN_WIDTH}×{MIN_HEIGHT} piksel)")
    print(LINE)
    total_small = sum(len(v) for v in small_images.values())
    if total_small == 0:
        print("    Çok küçük görsel bulunamadı. ✓")
    else:
        for cat in sorted(TARGET_CATEGORIES):
            indices = small_images.get(cat, [])
            if indices:
                print(f"    {cat}: {len(indices)} adet  (indeksler: {indices[:10]}{'…' if len(indices) > 10 else ''})")
        print(f"    TOPLAM: {total_small}")

    # ── 4) Bozuk görseller ────────────────────────────────────────────────
    print(f"\n{LINE}")
    print("  Okunamayan / Bozuk Görseller")
    print(LINE)
    if corrupt_count == 0:
        print("    Bozuk görsel bulunamadı. ✓")
    else:
        print(f"    Bozuk görsel sayısı: {corrupt_count}")

    if hash_error_count > 0:
        print(f"    Hash hesaplanamayan görsel sayısı: {hash_error_count}")

    # ── 5) Bölüm içi kopyalar ────────────────────────────────────────────
    intra_dupes = {h: locs for h, locs in hash_map.items() if len(locs) > 1}
    print(f"\n{LINE}")
    print(f"  Bölüm İçi Kopyalar  ({split_name})")
    print(LINE)
    if not intra_dupes:
        print("    Bölüm içi kopya bulunamadı. ✓")
    else:
        print(f"    {len(intra_dupes)} benzersiz görsel birden fazla kez tekrarlanıyor:")
        shown = 0
        for h, locs in intra_dupes.items():
            if shown >= 10:
                print(f"    … ve {len(intra_dupes) - 10} kopya grubu daha.")
                break
            idx_list = [str(loc[1]) for loc in locs]
            print(f"      SHA-256 …{h[:12]}  →  indeksler: {', '.join(idx_list)}")
            shown += 1

    return hash_map


# ── Bölümler arası kopya tespiti ─────────────────────────────────────────────


def cross_split_duplicates(
    hash_maps: dict[str, dict[str, list[tuple[str, int]]]],
) -> None:
    """train ve eval arasındaki birebir kopya görselleri raporlar."""
    print(f"\n{'═' * 60}")
    print("  Bölümler Arası Kopya Tespiti  (train ↔ eval)")
    print("═" * 60)

    splits = list(hash_maps.keys())
    if len(splits) < 2:
        print("    Karşılaştırılacak yeterli bölüm yok.")
        return

    # İlk iki bölümün hash kümelerinin kesişimi
    hashes_a = set(hash_maps[splits[0]].keys())
    hashes_b = set(hash_maps[splits[1]].keys())
    common = hashes_a & hashes_b

    if not common:
        print("    Bölümler arasında kopya bulunamadı. ✓")
    else:
        print(f"    {len(common)} görsel her iki bölümde de mevcut:")
        shown = 0
        for h in sorted(common):
            if shown >= 15:
                print(f"    … ve {len(common) - 15} kopya daha.")
                break
            locs_a = hash_maps[splits[0]][h]
            locs_b = hash_maps[splits[1]][h]
            a_indices = ", ".join(str(loc[1]) for loc in locs_a)
            b_indices = ", ".join(str(loc[1]) for loc in locs_b)
            print(
                f"      SHA-256 …{h[:12]}  →  "
                f"{splits[0]}[{a_indices}] ↔ {splits[1]}[{b_indices}]"
            )
            shown += 1


# ── Giriş noktası ────────────────────────────────────────────────────────────


def main() -> None:
    print("\n" + "█" * 60)
    print("  NutriAI — Veri Seti Denetim Raporu")
    print("█" * 60)
    print(f"  Veri seti       : {DATASET_NAME}")
    print(f"  Önbellek dizini : {CACHE_DIR}")
    print(f"  Hedef kategoriler: {', '.join(sorted(TARGET_CATEGORIES))}")
    print(f"  İncelenen bölümler: {', '.join(SPLITS_TO_AUDIT)}")

    # Veri setini Hugging Face önbelleğinden yükle
    try:
        dataset_dict = load_dataset(
            DATASET_NAME,
            cache_dir=str(CACHE_DIR),
        )
    except Exception as exc:
        print(f"\n  ❌  Veri seti yüklenemedi: {exc}")
        sys.exit(1)

    hash_maps: dict[str, dict[str, list[tuple[str, int]]]] = {}

    for split_name in SPLITS_TO_AUDIT:
        if split_name not in dataset_dict:
            print(f"\n  ⚠  '{split_name}' bölümü veri setinde bulunamadı, atlanıyor.")
            continue

        dataset = dataset_dict[split_name]

        # Etiket isimlerini çıkar
        label_names = None
        if hasattr(dataset, "features") and "label" in dataset.features:
            feat = dataset.features["label"]
            if hasattr(feat, "names"):
                label_names = feat.names

        hash_maps[split_name] = audit_split(dataset, split_name, label_names)

    # Bölümler arası kopya kontrolü
    if len(hash_maps) >= 2:
        cross_split_duplicates(hash_maps)

    print(f"\n{'█' * 60}")
    print("  Denetim tamamlandı.")
    print("█" * 60 + "\n")


if __name__ == "__main__":
    main()
