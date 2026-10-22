#!/usr/bin/env python3
"""
NutriAI — Veri Yükleme Test Scripti
===================================
Bu script, 'train_baseline.py' dosyasındaki veri işleme boru hattını (pipeline)
eğitim başlatmadan önce hızlı ve güvenli şekilde doğrulamak için tasarlanmıştır:

  1. 'train_baseline.py' içindeki mevcut doğrulama, yükleme ve dataset sınıflarını kullanır.
  2. 'clean_train.csv' ve 'clean_eval.csv' dosyalarını okur ve doğrular.
  3. İki liste arasında SHA-256 veri sızıntısı (leakage) olmadığını kontrol eder.
  4. Hugging Face veri setinden yalnızca 'train' ve 'eval' bölümlerini yerel önbellekten yükler ('test' açılmaz).
  5. CSV indekslerinin veri seti sınırları içinde olduğunu kontrol eder.
  6. 'TurkishFoodDataset' ve dönüşümleri kullanarak her bölümden 4 fotoğraflık test batch'i çeker.
  7. Görüntü tensörlerinin (4, 3, 224, 224) ve etiketlerin 0-3 aralığında olduğunu doğrular.
  8. Test başarılıysa bölüm başına fotoğraf sayısını ve 'VERI YUKLEME TESTI BASARILI' mesajını yazdırır.
  9. Hata durumunda açıklayıcı hata mesajı verir.
"""

from pathlib import Path
import sys

# ml/ dizinini sys.path'e ekleyerek her konumdan sorunsuz çalışabilmesini sağla
ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from datasets import Image as DatasetImage, load_dataset
import torch
from torch.utils.data import DataLoader

from train_baseline import (
    CACHE_DIR,
    CLASS_NAMES,
    DATASET_NAME,
    EVAL_CSV,
    LABEL_TO_IDX,
    NUM_CLASSES,
    TRAIN_CSV,
    TurkishFoodDataset,
    get_transforms,
    load_and_validate_csv,
    verify_indices_in_bounds,
    verify_no_data_leakage,
)

LINE = "─" * 60
DOUBLE_LINE = "═" * 60
TEST_BATCH_SIZE = 4
EXPECTED_CHANNELS = 3
EXPECTED_SIZE = 224


def run_data_loading_test() -> None:
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — Veri Yükleme Doğrulama Testi")
    print(DOUBLE_LINE)

    try:
        # ── Adım 1 & 2: CSV listelerinin okunması ve doğrulanması ──────────
        print(f"\n{LINE}")
        print("  1) CSV Listelerinin Doğrulanması")
        print(LINE)
        train_records = load_and_validate_csv(TRAIN_CSV, "train")
        eval_records = load_and_validate_csv(EVAL_CSV, "eval")
        print(f"    ✓ train listesi başarıyla okundu: {len(train_records):,} örnek")
        print(f"    ✓ eval listesi başarıyla okundu : {len(eval_records):,} örnek")

        # ── Adım 3: Veri sızıntısı (leakage) kontrolü ─────────────────────
        print(f"\n{LINE}")
        print("  2) Veri Sızıntısı (Data Leakage) Denetimi")
        print(LINE)
        verify_no_data_leakage(train_records, eval_records)
        print("    ✓ Eğitim ve doğrulama arasında sıfır ortak SHA-256 hash'i doğrulandı.")

        # ── Adım 4: Hugging Face veri setinden train ve eval yüklenmesi ───
        print(f"\n{LINE}")
        print("  3) Hugging Face Önbelleğinden Bölümlerin Yüklenmesi")
        print(LINE)
        print(f"    Önbellek dizini: {CACHE_DIR}")

        hf_train = load_dataset(
            DATASET_NAME,
            split="train",
            cache_dir=str(CACHE_DIR),
        ).cast_column("image", DatasetImage(decode=False))

        hf_eval = load_dataset(
            DATASET_NAME,
            split="eval",
            cache_dir=str(CACHE_DIR),
        ).cast_column("image", DatasetImage(decode=False))

        print(f"    ✓ 'train' bölümü yüklendi ({len(hf_train):,} toplam örnek).")
        print(f"    ✓ 'eval' bölümü yüklendi ({len(hf_eval):,} toplam örnek).")
        print("    ✓ 'test' bölümü açılmadı / yüklenmedi.")

        # ── Adım 5: İndekslerin sınır denetimi ─────────────────────────────
        print(f"\n{LINE}")
        print("  4) Veri Seti İndeks Sınır Denetimi")
        print(LINE)
        verify_indices_in_bounds(train_records, len(hf_train), "train")
        verify_indices_in_bounds(eval_records, len(hf_eval), "eval")
        print(f"    ✓ train indeksleri 0 ile {len(hf_train)-1} sınırları içinde.")
        print(f"    ✓ eval indeksleri 0 ile {len(hf_eval)-1} sınırları içinde.")

        # ── Adım 6 & 7: Dataset ve DataLoader ile 4'er fotoğraflık batch ──
        print(f"\n{LINE}")
        print("  5) Örnek Batch Oluşturma ve Tensör Boyut Doğrulaması")
        print(LINE)
        train_transform, eval_transform = get_transforms()

        train_dataset = TurkishFoodDataset(
            hf_dataset=hf_train,
            records=train_records,
            label_to_idx=LABEL_TO_IDX,
            transform=train_transform,
        )
        eval_dataset = TurkishFoodDataset(
            hf_dataset=hf_eval,
            records=eval_records,
            label_to_idx=LABEL_TO_IDX,
            transform=eval_transform,
        )

        train_loader = DataLoader(train_dataset, batch_size=TEST_BATCH_SIZE, shuffle=False)
        eval_loader = DataLoader(eval_dataset, batch_size=TEST_BATCH_SIZE, shuffle=False)

        # Train batch kontrolü
        train_images, train_targets = next(iter(train_loader))
        expected_shape = torch.Size([TEST_BATCH_SIZE, EXPECTED_CHANNELS, EXPECTED_SIZE, EXPECTED_SIZE])

        if train_images.shape != expected_shape:
            raise ValueError(
                f"Train görüntü tensör boyutu hatalı! Beklenen: {expected_shape}, "
                f"Alınan: {train_images.shape}"
            )

        for t in train_targets:
            target_val = t.item()
            if target_val < 0 or target_val >= NUM_CLASSES:
                raise ValueError(
                    f"Train etiket değeri sınır dışı: {target_val} (Beklenen: 0-{NUM_CLASSES-1})"
                )

        train_label_names = [CLASS_NAMES[t.item()] for t in train_targets]
        print(f"    ✓ Train batch boyutu     : {train_images.shape} (dtype: {train_images.dtype})")
        print(f"    ✓ Train batch etiketleri : {train_targets.tolist()} ({train_label_names})")

        # Eval batch kontrolü
        eval_images, eval_targets = next(iter(eval_loader))

        if eval_images.shape != expected_shape:
            raise ValueError(
                f"Eval görüntü tensör boyutu hatalı! Beklenen: {expected_shape}, "
                f"Alınan: {eval_images.shape}"
            )

        for t in eval_targets:
            target_val = t.item()
            if target_val < 0 or target_val >= NUM_CLASSES:
                raise ValueError(
                    f"Eval etiket değeri sınır dışı: {target_val} (Beklenen: 0-{NUM_CLASSES-1})"
                )

        eval_label_names = [CLASS_NAMES[t.item()] for t in eval_targets]
        print(f"    ✓ Eval batch boyutu      : {eval_images.shape} (dtype: {eval_images.dtype})")
        print(f"    ✓ Eval batch etiketleri  : {eval_targets.tolist()} ({eval_label_names})")

        # ── Adım 8: Sonuç Raporu ──────────────────────────────────────────
        print(f"\n{DOUBLE_LINE}")
        print("  ÖZET RAPOR:")
        print(DOUBLE_LINE)
        print(f"    Eğitim (train) temiz örnek sayısı   : {len(train_records):,}")
        print(f"    Doğrulama (eval) temiz örnek sayısı : {len(eval_records):,}")
        print(f"    Hedef sınıflar                      : {NUM_CLASSES} ({', '.join(CLASS_NAMES)})")
        print(f"\n  ✅  VERI YUKLEME TESTI BASARILI")
        print(f"{DOUBLE_LINE}\n")

    except Exception as exc:
        print(f"\n{DOUBLE_LINE}")
        print("  ❌ VERI YUKLEME TESTI BASARISIZ OLDU!")
        print(DOUBLE_LINE)
        print(f"  Hata Detayı: {exc}")
        print(f"{DOUBLE_LINE}\n")
        sys.exit(1)


if __name__ == "__main__":
    run_data_loading_test()
