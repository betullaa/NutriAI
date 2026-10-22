"""
NutriAI — TurkishFoods-25 Çapraz Veri Güvenliği Denetimi

TurkishFoods-15 → TurkishFoods-25 geçişinde veri bütünlüğünü doğrular.

Kontroller:
  1. Her iki veri setinin sınıf adları ve sınıf başına örnek sayıları
  2. RGB PNG normalizasyonu + SHA-256 ile birebir kopya tespiti
  3. İki veri seti arasındaki ortak fotoğraflar
  4. Farklı etiket verilmiş aynı fotoğraflar
  5. TurkishFoods-15 eval → TurkishFoods-25 train sızıntı kontrolü
  6. TurkishFoods-25 kendi train/eval çakışma kontrolü
  7. Ortak 15 sınıf ve eklenen 10 sınıf doğrulaması

Çıktılar:
  - ml/outputs/turkishfoods_25_audit.json    (tam denetim raporu)
  - ml/outputs/turkishfoods_25_overlap.csv   (çakışan görsellerin listesi)

Kullanım:
  python audit_turkishfoods_25.py

ÖNEMLİ:
  - test bölümleri yüklenmez. Orijinal fotoğraflar değiştirilmez.
  - Her veri seti split="train" ve split="eval" parametreleriyle ayrı ayrı
    yüklenir; DatasetDict üzerinden tüm bölümlerin yüklenmesi engellenir.

Hash Yöntemi Hakkında Not:
  Bu betik SHA-256 hash'ini görselin RGB'ye dönüştürülüp PNG formatında
  kaydedilmiş haline uygular. Bu yöntem:
  - Birebir aynı piksel içeriğine sahip görselleri KESINLIKLE yakalar;
    orijinal dosya formatı (JPEG, PNG, WebP vb.) veya metadata farkları
    sonucu etkilemez çünkü karşılaştırma normalize edilmiş piksel
    verisine dayanır.
  - Farklı JPEG sıkıştırma kaliteleriyle kaydedilmiş, görsel olarak
    neredeyse aynı ama piksel düzeyinde küçük farklar içeren dosyaları
    YAKALAYAMAZ. JPEG kayıplı bir format olduğundan, aynı orijinal
    görselin farklı kalite ayarlarıyla kaydedilmiş iki kopyası farklı
    piksel değerleri üretir ve dolayısıyla farklı SHA-256 hash'lerine
    sahip olur.
  - Kırpma, yeniden boyutlandırma, renk düzeltmesi gibi düzenlemeler
    yapılmış görselleri de YAKALAYAMAZ.
  Bu nedenle bu denetim yalnızca "piksel düzeyinde birebir eşleme"
  garantisi verir; algısal benzerlik için perceptual hashing (pHash)
  gibi ek yöntemler gerekir.
"""

import csv
import hashlib
import io
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from datasets import Image as DatasetImage, load_dataset
from PIL import Image

# ── Yapılandırma ──────────────────────────────────────────────────────────────

DS_15 = "yunusserhat/TurkishFoods-15"
DS_25 = "yunusserhat/TurkishFoods-25"
CACHE_DIR = Path(__file__).resolve().parent / "data" / "hf_cache"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

SPLITS = ["train", "eval"]          # test bölümleri kesinlikle yüklenmez

LINE = "─" * 60
DOUBLE_LINE = "═" * 60

# ── Yardımcı fonksiyonlar ────────────────────────────────────────────────────


def _image_hash(img: Image.Image) -> str | None:
    """Görselin ham piksel verisinden SHA-256 özeti üretir.

    Tutarlılık için görsel RGB'ye çevrilip PNG formatında kaydedilir.
    Hata durumunda None döner.
    """
    try:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return hashlib.sha256(buf.getvalue()).hexdigest()
    except Exception:
        return None


def _open_from_raw(raw: dict) -> Image.Image | None:
    """Ham bayt sözlüğünden veya dosya yolundan Pillow görseli açar."""
    img_bytes = raw.get("bytes")
    if img_bytes:
        return Image.open(io.BytesIO(img_bytes))

    import os
    img_path = raw.get("path")
    if img_path and os.path.isfile(img_path):
        return Image.open(img_path)

    return None


def _safe_open_image(example: dict) -> Image.Image | None:
    """Görseli güvenli şekilde açar, doğrular; bozuksa None döner."""
    raw = example.get("image")
    if raw is None:
        return None

    try:
        if isinstance(raw, dict):
            img = _open_from_raw(raw)
        elif isinstance(raw, Image.Image):
            img = raw
        else:
            return None

        if img is None:
            return None

        img.verify()
        img.close()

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


def _resolve_label(example: dict, label_names: list[str] | None) -> str:
    """Veri setindeki bir örnekten kategori adını çıkarır."""
    label = example.get("label")
    if label_names is not None and isinstance(label, int):
        return label_names[label]
    return str(label)


def _get_label_names(dataset) -> list[str] | None:
    """Veri setinden etiket isimlerini çıkarır."""
    if hasattr(dataset, "features") and "label" in dataset.features:
        feat = dataset.features["label"]
        if hasattr(feat, "names"):
            return feat.names
    return None


# ── Veri seti hash taraması ──────────────────────────────────────────────────


def scan_split(
    dataset,
    dataset_name: str,
    split_name: str,
    label_names: list[str] | None,
) -> dict[str, tuple[str, str, int]]:
    """Tek bir bölümün tüm görsellerini tarayarak SHA-256 hash haritası döner.

    Returns:
        hash_map: {sha256: (dataset_name, split_name, index, label)}
                  Aynı hash birden fazla bulunursa son bulunan kaydedilir;
                  ancak asıl çakışma tespiti sonradan yapılır.
    """
    dataset = dataset.cast_column("image", DatasetImage(decode=False))

    hash_map: dict[str, list[tuple[str, str, int, str]]] = defaultdict(list)
    class_counts: dict[str, int] = defaultdict(int)
    corrupt_count = 0
    total = len(dataset)

    print(f"\n  ⏳  {dataset_name} / {split_name} taranıyor  ({total:,} örnek)…")

    for idx, example in enumerate(dataset):
        label_str = _resolve_label(example, label_names)
        class_counts[label_str] += 1

        img = _safe_open_image(example)
        if img is None:
            corrupt_count += 1
            continue

        try:
            h = _image_hash(img)
            if h is not None:
                hash_map[h].append((dataset_name, split_name, idx, label_str))
        finally:
            img.close()

        if (idx + 1) % 500 == 0:
            print(f"      …{idx + 1:,}/{total:,} işlendi")

    print(f"  ✓  Tarama tamamlandı. Bozuk: {corrupt_count}")

    return hash_map, class_counts, corrupt_count


# ── Sınıf karşılaştırması ────────────────────────────────────────────────────


def compare_classes(
    classes_15: set[str],
    classes_25: set[str],
) -> dict:
    """Ortak 15 sınıfı ve eklenen 10 sınıfı doğrular."""
    common = sorted(classes_15 & classes_25)
    only_in_15 = sorted(classes_15 - classes_25)
    only_in_25 = sorted(classes_25 - classes_15)

    print(f"\n{DOUBLE_LINE}")
    print("  Sınıf Karşılaştırması")
    print(DOUBLE_LINE)
    print(f"  TurkishFoods-15 sınıf sayısı : {len(classes_15)}")
    print(f"  TurkishFoods-25 sınıf sayısı : {len(classes_25)}")
    print(f"  Ortak sınıf sayısı           : {len(common)}")
    print(f"  Yalnızca TF-15'te            : {len(only_in_15)}")
    print(f"  Yalnızca TF-25'te (eklenen)  : {len(only_in_25)}")

    if common:
        print(f"\n  Ortak sınıflar ({len(common)}):")
        for c in common:
            print(f"    • {c}")

    if only_in_15:
        print(f"\n  ⚠  Yalnızca TF-15'te bulunan ({len(only_in_15)}):")
        for c in only_in_15:
            print(f"    • {c}")

    if only_in_25:
        print(f"\n  Eklenen sınıflar ({len(only_in_25)}):")
        for c in only_in_25:
            print(f"    • {c}")

    # Beklenen: 15 ortak, 10 eklenen, 0 yalnızca TF-15
    validation = {
        "common_count_expected_15": len(common) == 15,
        "added_count_expected_10": len(only_in_25) == 10,
        "none_removed": len(only_in_15) == 0,
    }

    if all(validation.values()):
        print("\n  ✅  Sınıf yapısı beklentilerle uyumlu.")
    else:
        print("\n  ⚠  Sınıf yapısında beklenmeyen durum!")
        for key, ok in validation.items():
            status = "✓" if ok else "✗"
            print(f"    {status}  {key}")

    return {
        "common_classes": common,
        "only_in_tf15": only_in_15,
        "only_in_tf25_added": only_in_25,
        "validation": validation,
    }


# ── Çakışma tespiti ─────────────────────────────────────────────────────────


def detect_overlaps(
    all_hashes: dict[str, list[tuple[str, str, int, str]]],
) -> dict:
    """Tüm bölümler / veri setleri arası çakışmaları tespit eder.

    Her hash girişinde (dataset_name, split_name, index, label) tuple'ları var.
    Birden fazla giriş olan hash'ler çakışma olarak raporlanır.

    Özel kontroller:
      - TF-15 eval  →  TF-25 train  sızıntısı
      - TF-25 train ↔  TF-25 eval   iç çakışma
      - Farklı etiketlenmiş aynı görseller
    """
    results = {
        "cross_dataset_overlaps": [],       # TF-15 ↔ TF-25 ortak görseller
        "tf15_eval_in_tf25_train": [],      # Sızıntı: TF-15 eval → TF-25 train
        "tf25_internal_overlaps": [],       # TF-25 train ↔ TF-25 eval
        "label_mismatches": [],             # Aynı görsel, farklı etiket
        "total_shared_images": 0,
    }

    overlap_rows = []  # CSV çıktısı için

    for sha, entries in all_hashes.items():
        if len(entries) < 2:
            continue

        # Hangi (dataset, split) çiftlerinde bulunuyor?
        locations = defaultdict(list)
        for ds_name, split_name, idx, label in entries:
            key = (ds_name, split_name)
            locations[key].append((idx, label))

        ds_split_keys = set(locations.keys())

        # Her ikisindeki tüm etiketleri topla
        all_labels = set()
        for _, _, _, label in entries:
            all_labels.add(label)

        is_label_mismatch = len(all_labels) > 1

        # ── 1) Çapraz veri seti çakışması ────────────────────────────
        tf15_keys = {k for k in ds_split_keys if k[0] == DS_15}
        tf25_keys = {k for k in ds_split_keys if k[0] == DS_25}

        if tf15_keys and tf25_keys:
            record = {
                "sha256": sha,
                "labels": sorted(all_labels),
                "label_mismatch": is_label_mismatch,
                "tf15_locations": {
                    split: [(idx, lbl) for idx, lbl in locations[(DS_15, split)]]
                    for (_, split) in tf15_keys
                    if (DS_15, split) in locations
                },
                "tf25_locations": {
                    split: [(idx, lbl) for idx, lbl in locations[(DS_25, split)]]
                    for (_, split) in tf25_keys
                    if (DS_25, split) in locations
                },
            }
            results["cross_dataset_overlaps"].append(record)

            # CSV satırı — SHA-256 tam 64 karakter olarak kaydedilir
            for (_, s15) in tf15_keys:
                for idx15, lbl15 in locations[(DS_15, s15)]:
                    for (_, s25) in tf25_keys:
                        for idx25, lbl25 in locations[(DS_25, s25)]:
                            overlap_rows.append({
                                "sha256": sha,
                                "tf15_split": s15,
                                "tf15_index": idx15,
                                "tf15_label": lbl15,
                                "tf25_split": s25,
                                "tf25_index": idx25,
                                "tf25_label": lbl25,
                                "label_mismatch": is_label_mismatch,
                                "overlap_type": "cross_dataset",
                            })

        # ── 2) TF-15 eval → TF-25 train sızıntısı ───────────────────
        if (DS_15, "eval") in ds_split_keys and (DS_25, "train") in ds_split_keys:
            leak = {
                "sha256": sha,
                "tf15_eval_indices": [idx for idx, _ in locations[(DS_15, "eval")]],
                "tf25_train_indices": [idx for idx, _ in locations[(DS_25, "train")]],
                "labels": sorted(all_labels),
                "label_mismatch": is_label_mismatch,
            }
            results["tf15_eval_in_tf25_train"].append(leak)

            for idx15, lbl15 in locations[(DS_15, "eval")]:
                for idx25, lbl25 in locations[(DS_25, "train")]:
                    overlap_rows.append({
                        "sha256": sha,
                        "tf15_split": "eval",
                        "tf15_index": idx15,
                        "tf15_label": lbl15,
                        "tf25_split": "train",
                        "tf25_index": idx25,
                        "tf25_label": lbl25,
                        "label_mismatch": is_label_mismatch,
                        "overlap_type": "tf15_eval_to_tf25_train_leak",
                    })

        # ── 3) TF-25 iç çakışma (train ↔ eval) ─────────────────────
        if (DS_25, "train") in ds_split_keys and (DS_25, "eval") in ds_split_keys:
            internal = {
                "sha256": sha,
                "train_indices": [idx for idx, _ in locations[(DS_25, "train")]],
                "eval_indices": [idx for idx, _ in locations[(DS_25, "eval")]],
                "labels": sorted(all_labels),
                "label_mismatch": is_label_mismatch,
            }
            results["tf25_internal_overlaps"].append(internal)

            for idx_tr, lbl_tr in locations[(DS_25, "train")]:
                for idx_ev, lbl_ev in locations[(DS_25, "eval")]:
                    overlap_rows.append({
                        "sha256": sha,
                        "tf15_split": "",
                        "tf15_index": "",
                        "tf15_label": "",
                        "tf25_split": f"train[{idx_tr}]↔eval[{idx_ev}]",
                        "tf25_index": idx_tr,
                        "tf25_label": f"{lbl_tr} / {lbl_ev}",
                        "label_mismatch": lbl_tr != lbl_ev,
                        "overlap_type": "tf25_internal",
                    })

        # ── 4) Farklı etiketlenmiş görseller ────────────────────────
        if is_label_mismatch:
            mismatch = {
                "sha256": sha,
                "labels": sorted(all_labels),
                "locations": [
                    {
                        "dataset": ds,
                        "split": sp,
                        "index": idx,
                        "label": lbl,
                    }
                    for ds, sp, idx, lbl in entries
                ],
            }
            results["label_mismatches"].append(mismatch)

    results["total_shared_images"] = len(results["cross_dataset_overlaps"])

    return results, overlap_rows


# ── Raporlama ────────────────────────────────────────────────────────────────


def print_overlap_report(results: dict) -> None:
    """Çakışma sonuçlarını konsola yazdırır."""

    print(f"\n{DOUBLE_LINE}")
    print("  Çapraz Veri Seti Çakışma Raporu")
    print(DOUBLE_LINE)

    # Genel özet
    print(f"\n{LINE}")
    print("  Genel Özet")
    print(LINE)
    print(f"  Ortak görsel sayısı (TF-15 ↔ TF-25)    : {results['total_shared_images']}")
    print(f"  TF-15 eval → TF-25 train sızıntıları   : {len(results['tf15_eval_in_tf25_train'])}")
    print(f"  TF-25 iç çakışma (train ↔ eval)         : {len(results['tf25_internal_overlaps'])}")
    print(f"  Farklı etiketlenmiş aynı görseller      : {len(results['label_mismatches'])}")

    # TF-15 eval → TF-25 train sızıntısı detayı
    leaks = results["tf15_eval_in_tf25_train"]
    print(f"\n{LINE}")
    print("  TF-15 eval → TF-25 train Sızıntı Detayı")
    print(LINE)
    if not leaks:
        print("  ✅  Sızıntı bulunamadı.")
    else:
        print(f"  ⚠  {len(leaks)} görsel TF-15 eval'den TF-25 train'e sızmış!")
        for i, leak in enumerate(leaks[:20]):
            print(
                f"    {i+1:3d}. SHA …{leak['sha256'][:12]}  "
                f"TF15-eval{leak['tf15_eval_indices']}  →  "
                f"TF25-train{leak['tf25_train_indices']}  "
                f"etiketler: {leak['labels']}"
                f"{'  ⚠ FARKLI ETİKET' if leak['label_mismatch'] else ''}"
            )
        if len(leaks) > 20:
            print(f"    … ve {len(leaks) - 20} sızıntı daha.")

    # TF-25 iç çakışma
    internals = results["tf25_internal_overlaps"]
    print(f"\n{LINE}")
    print("  TF-25 İç Çakışma (train ↔ eval)")
    print(LINE)
    if not internals:
        print("  ✅  TF-25 train/eval arasında çakışma yok.")
    else:
        print(f"  ⚠  {len(internals)} görsel hem train hem eval'de mevcut!")
        for i, item in enumerate(internals[:20]):
            print(
                f"    {i+1:3d}. SHA …{item['sha256'][:12]}  "
                f"train{item['train_indices']}  ↔  eval{item['eval_indices']}  "
                f"etiketler: {item['labels']}"
            )
        if len(internals) > 20:
            print(f"    … ve {len(internals) - 20} çakışma daha.")

    # Farklı etiket
    mismatches = results["label_mismatches"]
    print(f"\n{LINE}")
    print("  Farklı Etiketlenmiş Aynı Görseller")
    print(LINE)
    if not mismatches:
        print("  ✅  Tüm ortak görseller tutarlı şekilde etiketlenmiş.")
    else:
        print(f"  ⚠  {len(mismatches)} görsel farklı etiketlerle mevcut!")
        for i, item in enumerate(mismatches[:20]):
            print(f"    {i+1:3d}. SHA …{item['sha256'][:12]}  etiketler: {item['labels']}")
            for loc in item["locations"]:
                print(f"          {loc['dataset']} / {loc['split']} [{loc['index']}] → {loc['label']}")
        if len(mismatches) > 20:
            print(f"    … ve {len(mismatches) - 20} uyumsuzluk daha.")


# ── Dosya çıktıları ──────────────────────────────────────────────────────────


def save_json_report(
    class_info: dict,
    class_counts_all: dict,
    overlap_results: dict,
    elapsed: float,
    output_path: Path,
) -> None:
    """Tam denetim raporunu JSON olarak kaydeder."""
    report = {
        "audit_name": "TurkishFoods-25 Çapraz Veri Güvenliği Denetimi",
        "datasets": [DS_15, DS_25],
        "splits_audited": SPLITS,
        "elapsed_seconds": round(elapsed, 1),
        "hash_method": (
            "RGB PNG normalizasyonu + SHA-256. Görseller RGB'ye dönüştürülüp "
            "PNG olarak kaydedildikten sonra hash alınır. Bu yöntem birebir "
            "aynı piksel içeriğine sahip görselleri kesinlikle yakalar; ancak "
            "farklı JPEG sıkıştırma kaliteleriyle kaydedilmiş, görsel olarak "
            "benzer ama piksel düzeyinde farklı dosyaları yakalayamaz."
        ),
        "class_comparison": class_info,
        "class_counts": class_counts_all,
        "overlap_summary": {
            "total_shared_images_tf15_tf25": overlap_results["total_shared_images"],
            "tf15_eval_to_tf25_train_leaks": len(overlap_results["tf15_eval_in_tf25_train"]),
            "tf25_internal_overlaps": len(overlap_results["tf25_internal_overlaps"]),
            "label_mismatches": len(overlap_results["label_mismatches"]),
        },
        "cross_dataset_overlap_details": overlap_results["cross_dataset_overlaps"],
        "tf15_eval_to_tf25_train_leak_details": overlap_results["tf15_eval_in_tf25_train"],
        "tf25_internal_overlap_details": overlap_results["tf25_internal_overlaps"],
        "label_mismatch_details": overlap_results["label_mismatches"],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  📄  JSON raporu kaydedildi: {output_path}")


def save_overlap_csv(
    overlap_rows: list[dict],
    output_path: Path,
) -> None:
    """Çakışan görsellerin listesini CSV olarak kaydeder."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not overlap_rows:
        # Boş CSV oluştur (yalnızca başlık)
        fieldnames = [
            "sha256", "tf15_split", "tf15_index", "tf15_label",
            "tf25_split", "tf25_index", "tf25_label",
            "label_mismatch", "overlap_type",
        ]
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
        print(f"  📄  CSV raporu kaydedildi (çakışma yok): {output_path}")
        return

    fieldnames = list(overlap_rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(overlap_rows)
    print(f"  📄  CSV raporu kaydedildi ({len(overlap_rows)} satır): {output_path}")


# ── Ana fonksiyon ────────────────────────────────────────────────────────────


def main() -> None:
    start_time = time.time()

    print("\n" + "█" * 60)
    print("  NutriAI — TurkishFoods-25 Çapraz Veri Güvenliği Denetimi")
    print("█" * 60)
    print(f"  Veri setleri     : {DS_15}, {DS_25}")
    print(f"  Bölümler         : {', '.join(SPLITS)}")
    print(f"  Önbellek dizini  : {CACHE_DIR}")
    print(f"  test bölümü      : YÜKLENMİYOR")

    # ── 1) Veri setlerini yükle (yalnızca train & eval, split bazlı) ─────
    #    Her bölüm ayrı ayrı split= parametresiyle yüklenir.
    #    Bu sayede test bölümü hiçbir koşulda belleğe alınmaz.
    print(f"\n{DOUBLE_LINE}")
    print("  Veri Setleri Yükleniyor  (split bazlı, test HARİÇ)")
    print(DOUBLE_LINE)

    # {dataset_name: {split_name: Dataset}}
    loaded: dict[str, dict[str, object]] = {DS_15: {}, DS_25: {}}

    for ds_name in [DS_15, DS_25]:
        for split in SPLITS:
            try:
                ds_split = load_dataset(
                    ds_name,
                    split=split,
                    cache_dir=str(CACHE_DIR),
                )
                loaded[ds_name][split] = ds_split
                print(f"  ✓  {ds_name} / {split} yüklendi  ({len(ds_split):,} örnek)")
            except Exception as exc:
                print(
                    f"  ❌  {ds_name} / {split} bölümü yüklenemedi: {exc}\n"
                    f"      Bu bölüm denetim için zorunludur. Program durduruluyor."
                )
                sys.exit(1)

    # ── 2) Sınıf bilgilerini çıkar ──────────────────────────────────────
    # Etiket isimlerini ilk yüklenen bölümden çıkar
    label_names_15 = _get_label_names(loaded[DS_15]["train"])
    label_names_25 = _get_label_names(loaded[DS_25]["train"])

    classes_15 = set(label_names_15) if label_names_15 else set()
    classes_25 = set(label_names_25) if label_names_25 else set()

    class_info = compare_classes(classes_15, classes_25)

    # ── 3) Tüm bölümleri tara ───────────────────────────────────────────
    print(f"\n{DOUBLE_LINE}")
    print("  SHA-256 Hash Taraması Başlıyor")
    print(DOUBLE_LINE)

    # Tüm hash'leri birleştireceğimiz ana harita
    # {sha256: [(dataset, split, index, label), ...]}
    global_hashes: dict[str, list[tuple[str, str, int, str]]] = defaultdict(list)

    # Sınıf sayıları raporu
    class_counts_all: dict[str, dict[str, dict[str, int]]] = {}

    for ds_name in [DS_15, DS_25]:
        label_names = label_names_15 if ds_name == DS_15 else label_names_25
        class_counts_all[ds_name] = {}
        for split in SPLITS:
            hash_map, class_counts, corrupt = scan_split(
                loaded[ds_name][split], ds_name, split, label_names,
            )

            class_counts_all[ds_name][split] = dict(class_counts)

            # Global hash haritasına birleştir
            for sha, entries in hash_map.items():
                global_hashes[sha].extend(entries)

    # Sınıf sayılarını raporla
    print(f"\n{DOUBLE_LINE}")
    print("  Sınıf Başına Örnek Sayıları")
    print(DOUBLE_LINE)

    for ds_name in [DS_15, DS_25]:
        print(f"\n  {ds_name}:")
        if ds_name not in class_counts_all:
            print("    Veri bulunamadı.")
            continue
        for split in SPLITS:
            if split not in class_counts_all[ds_name]:
                continue
            counts = class_counts_all[ds_name][split]
            print(f"\n    {split} ({sum(counts.values()):,} toplam):")
            for cls in sorted(counts.keys()):
                print(f"      {cls:<25s}  {counts[cls]:>5,}")

    # ── 4) Çakışma tespiti ───────────────────────────────────────────────
    overlap_results, overlap_rows = detect_overlaps(global_hashes)
    print_overlap_report(overlap_results)

    # ── 5) Sonuçları kaydet ──────────────────────────────────────────────
    elapsed = time.time() - start_time

    json_path = OUTPUT_DIR / "turkishfoods_25_audit.json"
    csv_path = OUTPUT_DIR / "turkishfoods_25_overlap.csv"

    save_json_report(class_info, class_counts_all, overlap_results, elapsed, json_path)
    save_overlap_csv(overlap_rows, csv_path)

    # ── Son özet ─────────────────────────────────────────────────────────
    print(f"\n{'█' * 60}")
    print("  Denetim Tamamlandı")
    print(f"{'█' * 60}")
    print(f"  Süre: {elapsed:.1f} saniye")
    print(f"  JSON: {json_path}")
    print(f"  CSV : {csv_path}")

    # Kritik uyarılar
    leaks = len(overlap_results["tf15_eval_in_tf25_train"])
    internals = len(overlap_results["tf25_internal_overlaps"])
    mismatches = len(overlap_results["label_mismatches"])

    if leaks > 0 or internals > 0 or mismatches > 0:
        print(f"\n  ⚠  DİKKAT: Veri güvenliği sorunları tespit edildi!")
        if leaks > 0:
            print(f"     → {leaks} görsel TF-15 eval'den TF-25 train'e sızmış")
        if internals > 0:
            print(f"     → {internals} görsel TF-25 train/eval arasında çakışıyor")
        if mismatches > 0:
            print(f"     → {mismatches} görsel farklı etiketlerle mevcut")
    else:
        print(f"\n  ✅  Veri güvenliği sorunları bulunamadı.")

    print()


if __name__ == "__main__":
    main()
