#!/usr/bin/env python3
"""
NutriAI — MobileNetV3-Small Görüntü Tahmin Scripti
==================================================
Bu script, eğitilmiş baseline modelini ('ml/models/mobilenetv3_small_baseline.pt')
kullanarak harici bir yemek fotoğrafı üzerinde sınıflandırma yapar.

Özellikler:
  1. Kaydedilmiş model ağırlıklarını ve sınıf listesini checkpoint'ten yükler.
  2. Fotoğrafı Pillow ile RGB formatında güvenle açar.
  3. Eğitim doğrulamasındaki dönüşümleri uygular: Resize(256), CenterCrop(224), ImageNet normalizasyonu.
  4. CUDA varsa GPU, yoksa CPU üzerinde 'torch.inference_mode()' ile hızlı çıkarım yapar.
  5. 4 yemek sınıfı için Softmax skorlarını büyükten küçüğe sıralayarak raporlar.
  6. Softmax skorlarının kalibre edilmiş olasılıklar olmadığını ve kapalı dünya varsayımını açıkça belirtir.
"""

import argparse
from pathlib import Path
import sys

from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

# ── Varsayılan Yollar ve Sabitler ─────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = SCRIPT_DIR / "models" / "mobilenetv3_small_baseline.pt"

IMAGE_SIZE = 224
CROP_SIZE = 256

LINE = "─" * 60
DOUBLE_LINE = "═" * 60


# ── Model Yükleme Fonksiyonu ──────────────────────────────────────────────────


def load_trained_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, list[str], dict]:
    """
    Eğitilmiş model dosyasını yükler, mimariyi kurar ve eval moduna geçirir.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"❌ Model dosyası bulunamadı:\n  -> {checkpoint_path}\n"
            f"Lütfen önce 'ml/train_baseline.py' scriptini çalıştırarak modeli eğitin."
        )

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    except Exception as exc:
        raise RuntimeError(f"❌ Checkpoint dosyası okunamadı veya bozuk: {exc}")

    class_names = checkpoint.get("class_names")
    if not class_names or not isinstance(class_names, list):
        raise ValueError(
            "❌ Checkpoint içerisinde geçerli bir 'class_names' listesi bulunamadı!"
        )

    num_classes = len(class_names)

    # MobileNetV3-Small mimarisini oluştur (ağırlıkları checkpoint'ten alacağımız için weights=None)
    try:
        model = models.mobilenet_v3_small(weights=None)
    except (AttributeError, TypeError):
        model = models.mobilenet_v3_small(pretrained=False)

    # Son sınıflandırma katmanını sınıf sayısına göre ayarla
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)

    # Ağırlıkları yükle
    state_dict = checkpoint.get("model_state_dict")
    if state_dict is None:
        raise ValueError("❌ Checkpoint içinde 'model_state_dict' anahtarı bulunamadı!")

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, class_names, checkpoint


# ── Görsel Yükleme ve Ön İşleme ──────────────────────────────────────────────


def load_and_preprocess_image(image_path: Path) -> torch.Tensor:
    """
    Görüntüyü Pillow ile açar, doğrular, RGB'ye dönüştürür ve
    doğrulama/çıkarım için gerekli normalizasyon adımlarını uygular.
    """
    if not image_path.is_file():
        raise FileNotFoundError(f"❌ Görsel dosyası bulunamadı:\n  -> {image_path}")

    try:
        with Image.open(image_path) as opened_img:
            pil_img = opened_img.convert("RGB")
    except Exception as exc:
        raise ValueError(
            f"❌ Görsel dosyası Pillow ile açılamadı veya dosya formatı desteklenmiyor:\n"
            f"  Dosya : {image_path}\n"
            f"  Hata  : {exc}"
        )

    # Doğrulama sırasında kullanılan deterministik dönüşümler
    eval_transform = transforms.Compose([
        transforms.Resize(CROP_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    try:
        tensor = eval_transform(pil_img)
    finally:
        pil_img.close()

    # Batch boyutu ekle: (1, 3, 224, 224)
    return tensor.unsqueeze(0)


# ── Çıkarım ve Tahmin Fonksiyonu ──────────────────────────────────────────────


def predict(
    image_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> None:
    """Tek bir görsel için sınıflandırma tahmini yürütür ve detaylı rapor sunar."""
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — MobileNetV3-Small Görsel Tahmin Raporu")
    print(DOUBLE_LINE)

    # 1. Cihaz tespiti
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        device_desc = f"GPU ({torch.cuda.get_device_name(0)})"
    else:
        device_desc = "CPU"

    print(f"  Cihaz            : {device_desc}")
    print(f"  Görsel Yolu      : {image_path}")
    print(f"  Model Dosyası    : {model_path}")

    # 2. Modeli yükle
    model, class_names, checkpoint = load_trained_model(model_path, device)

    # 3. Görseli yükle ve hazırla
    input_tensor = load_and_preprocess_image(image_path).to(device)

    # 4. Çıkarım (Inference)
    with torch.inference_mode():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    # 5. Skorları sırala (büyükten küçüğe)
    scores = [
        (class_names[i], probabilities[i].item())
        for i in range(len(class_names))
    ]
    scores.sort(key=lambda item: item[1], reverse=True)

    top_class, top_score = scores[0]

    # 6. Sonuç tablosu
    print(f"\n{LINE}")
    print("  Tahmin Sonuçları (Softmax Skorları)")
    print(LINE)
    print(f"  🎯 En Olası Tahmin: {top_class.upper()}  (%{top_score * 100:.2f})")
    print()

    print(f"    {'Sıra':<6s} {'Kategori':<20s} {'Skor':>10s}  {'Görsel Dağılım'}")
    print(f"    {'-'*6} {'-'*20} {'-'*10}  {'-'*20}")
    for rank, (name, score) in enumerate(scores, start=1):
        bar_len = int(score * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        pct_str = f"%{score * 100:>6.2f}"
        print(f"    {rank:<6d} {name:<20s} {pct_str:>10s}  {bar}")

    # 7. Model Başarı Bilgisi (Checkpoint'ten varsa)
    epoch = checkpoint.get("epoch")
    val_acc = checkpoint.get("val_accuracy")
    val_loss = checkpoint.get("best_val_loss")
    if epoch is not None or val_acc is not None:
        print(f"\n{LINE}")
        print("  Model Eğitim Bilgisi")
        print(LINE)
        if epoch is not None:
            print(f"    Eğitim Epoch'u       : {epoch}")
        if val_acc is not None:
            print(f"    Doğrulama Doğruluğu  : %{val_acc * 100:.2f}")
        if val_loss is not None:
            print(f"    Doğrulama Kaybı (Loss): {val_loss:.4f}")

    # 8. Sınırlılıklar ve Uyarılar
    print(f"\n{LINE}")
    print("  ⚠  ÖNEMLİ METODOLOJİK BİLGİLENDİRME VE SINIRLILIKLAR")
    print(LINE)
    print(
        "  1. Kalibrasyon Uyarısı:\n"
        "     Yukarıdaki yüzdeler Softmax fonksiyonunun çıktısıdır; doğrudan\n"
        "     kalibre edilmiş gerçek güven olasılıkları (calibrated confidence) değildir.\n"
        "     Model, özellikle dağılım dışı (OOD) fotoğraflarda aşırı özgüvenli\n"
        "     (overconfident) yanıltıcı yüksek skorlar verebilir.\n\n"
        "  2. Kapalı Dünya Varsayımı (Closed-World Assumption):\n"
        f"     Model yalnızca 4 hedef yemek sınıfı ({', '.join(class_names)})\n"
        "     üzerinde eğitilmiştir. Bu dört sınıf dışındaki herhangi bir yemek,\n"
        "     farklı bir nesne veya ilgisiz bir fotoğraf verildiğinde model mecburen\n"
        "     bu 4 sınıftan birine yüksek skor atayarak YANLIŞ TAHMİN YAPACAKTIR."
    )
    print(f"{DOUBLE_LINE}\n")


# ── Giriş Noktası ────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NutriAI — MobileNetV3-Small Harici Görsel Tahmin Scripti",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            r"Kullanım Örneği:" "\n"
            r"  python ml/predict_image.py C:\fotograflar\manti.jpg" "\n"
            r"  python ml/predict_image.py C:\fotograflar\sarma.jpg --model-path ml\models\mobilenetv3_small_baseline.pt" "\n"
        ),
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Tahmin yapılacak yemek fotoğrafının dosya yolu",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help=f"Model checkpoint dosya yolu (Varsayılan: {DEFAULT_MODEL_PATH})",
    )

    args = parser.parse_args()

    image_path = Path(args.image_path)
    model_path = Path(args.model_path)

    try:
        predict(image_path=image_path, model_path=model_path)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n{DOUBLE_LINE}")
        print("  ❌ TAHMİN İŞLEMİ GERÇEKLEŞTİRİLEMEDİ")
        print(DOUBLE_LINE)
        print(f"  {exc}")
        print(f"{DOUBLE_LINE}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
