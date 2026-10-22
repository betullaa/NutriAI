#!/usr/bin/env python3
"""
NutriAI — 25 Sınıflı MobileNetV3-Small Görsel Tahmin Scripti
============================================================
Bu script, eğitilmiş 25 sınıflı MobileNetV3-Small modelini kullanarak
kullanıcının vereceği harici bir yemek fotoğrafı üzerinde sınıflandırma yapar.

Özellikler:
  1. Modeli 'ml/models/mobilenetv3_small_25class.pt' checkpoint dosyasından yükler.
  2. torchvision üzerinden internetten ağırlık indirmeden (weights=None) mimariyi kurar.
  3. Checkpoint içindeki 'class_names' listesini doğrular ve sınıf sıralamasını teyit eder.
  4. Komut satırından '--image' / '-i' argümanı ile görsel dosya yolunu kabul eder.
  5. JPG, JPEG, PNG ve WEBP formatlarını destekler ve RGB'ye dönüştürür.
  6. Eğitimdeki doğrulama dönüşümlerini birebir uygular:
     Resize(256) -> CenterCrop(224) -> ToTensor() -> ImageNet Normalize.
  7. CUDA varsa GPU, yoksa CPU üzerinde 'torch.inference_mode()' ile hızlı çıkarım yapar.
  8. En olası tahmini ve en yüksek 5 sınıfın (Top-5) Softmax skorlarını yüzde olarak raporlar.
  9. Softmax olasılıklarının kalibre edilmiş güven puanı olmadığını açıkça belirtir.
 10. Modelin kapalı uçlu (closed-set) 25 sınıflı olduğunu, pizza veya yemek dışı
     görsellere de zorunlu olarak etiket atayacağını ve yanlış tahmin üretebileceğini bildirir.
 11. Görsel bulunamazsa veya açılamazsa açıklayıcı hata mesajı gösterir.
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
DEFAULT_MODEL_PATH = SCRIPT_DIR / "models" / "mobilenetv3_small_25class.pt"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

IMAGE_SIZE = 224
CROP_SIZE = 256

LINE = "─" * 70
DOUBLE_LINE = "═" * 70

# Beklenen 25 Sınıf Kümesi
EXPECTED_25_CLASSES = [
    "asure",
    "baklava",
    "biber_dolmasi",
    "borek",
    "cig_kofte",
    "enginar",
    "et_sote",
    "gozleme",
    "hamsi",
    "hunkar_begendi",
    "icli_kofte",
    "ispanak",
    "izmir_kofte",
    "karniyarik",
    "kebap",
    "kisir",
    "kuru_fasulye",
    "lahmacun",
    "lokum",
    "manti",
    "mucver",
    "pirinc_pilavi",
    "simit",
    "taze_fasulye",
    "yaprak_sarma",
]

# Kullanıcı Dostu Türkçe İsim Haritası
DISPLAY_NAMES = {
    "asure": "Aşure",
    "baklava": "Baklava",
    "biber_dolmasi": "Biber Dolması",
    "borek": "Börek",
    "cig_kofte": "Çiğ Köfte",
    "enginar": "Enginar",
    "et_sote": "Et Sote",
    "gozleme": "Gözleme",
    "hamsi": "Hamsi",
    "hunkar_begendi": "Hünkar Beğendi",
    "icli_kofte": "İçli Köfte",
    "ispanak": "Ispanak",
    "izmir_kofte": "İzmir Köfte",
    "karniyarik": "Karnıyarık",
    "kebap": "Kebap",
    "kisir": "Kısır",
    "kuru_fasulye": "Kuru Fasulye",
    "lahmacun": "Lahmacun",
    "lokum": "Lokum",
    "manti": "Mantı",
    "mucver": "Mücver",
    "pirinc_pilavi": "Pirinç Pilavı",
    "simit": "Simit",
    "taze_fasulye": "Taze Fasulye",
    "yaprak_sarma": "Yaprak Sarma",
}


# ── Model Yükleme Fonksiyonu ──────────────────────────────────────────────────


def load_trained_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, list[str], dict]:
    """
    Eğitilmiş 25 sınıflı modeli checkpoint dosyasından yükler.
    weights=None kullanılarak internetten ağırlık indirilmesi engellenir.
    Checkpoint içerisindeki sınıf listesini ve doğruluğunu teyit eder.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"❌ Model checkpoint dosyası bulunamadı:\n  -> {checkpoint_path}\n"
            f"Lütfen önce 'ml/train_25class.py' scriptini çalıştırarak modeli eğitin "
            f"veya dosya yolunun doğruluğundan emin olun."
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
    if num_classes != len(EXPECTED_25_CLASSES):
        raise ValueError(
            f"❌ Sınıf sayısı uyuşmazlığı: Checkpoint içinde {num_classes} sınıf tanımlı, "
            f"beklenen 25 sınıftır!"
        )

    # Beklenen 25 sınıfın tamamının mevcut olduğunu doğrula
    if set(class_names) != set(EXPECTED_25_CLASSES):
        missing = set(EXPECTED_25_CLASSES) - set(class_names)
        unexpected = set(class_names) - set(EXPECTED_25_CLASSES)
        raise ValueError(
            f"❌ Checkpoint sınıf listesi beklenen 25 sınıfla uyuşmuyor!\n"
            f"   Eksik sınıflar: {sorted(missing)}\n"
            f"   Beklenmeyen sınıflar: {sorted(unexpected)}"
        )

    # Mimariyi sıfırdan kur (weights=None ile internetten indirme yapılmaz)
    try:
        model = models.mobilenet_v3_small(weights=None)
    except (AttributeError, TypeError):
        model = models.mobilenet_v3_small(pretrained=False)

    # Son sınıflandırma katmanını 25 sınıfa ayarla
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)

    # Eğitilmiş ağırlıkları yükle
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
    Görseli doğrular, Pillow ile RGB olarak açar ve eğitimdeki doğrulama
    ön işlemesini (Resize 256 -> CenterCrop 224 -> ToTensor -> ImageNet Normalize) uygular.
    """
    if not image_path.is_file():
        raise FileNotFoundError(
            f"❌ Görsel dosyası bulunamadı:\n  -> {image_path}\n"
            f"Lütfen dosya yolunun doğruluğunu kontrol edin."
        )

    ext = image_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"❌ Desteklenmeyen görsel formatı: '{ext}'\n"
            f"Desteklenen formatlar: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    try:
        with Image.open(image_path) as opened_img:
            pil_img = opened_img.convert("RGB")
    except Exception as exc:
        raise ValueError(
            f"❌ Görsel dosyası açılamadı veya bozuk:\n"
            f"  Dosya : {image_path}\n"
            f"  Hata  : {exc}"
        )

    # Eğitimdeki doğrulama dönüşümleriyle birebir uyumlu pipeline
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


# ── Çıkarım ve Tahmin Raporlama ───────────────────────────────────────────────


def predict(
    image_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    top_k: int = 5,
) -> None:
    """Tek bir görsel için 25 sınıflı model çıkarımını yürütür ve Top-5 sonuçlarını sunar."""
    print(f"\n{DOUBLE_LINE}")
    print("  NutriAI — 25 Sınıflı Yemek Tahmin Raporu")
    print(DOUBLE_LINE)

    # 1. Cihaz Tespiti
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        device_desc = f"GPU ({torch.cuda.get_device_name(0)})"
    else:
        device_desc = "CPU"

    print(f"  Görsel Yolu      : {image_path.resolve()}")
    print(f"  Model Dosyası    : {model_path.resolve()}")
    print(f"  Çalışma Cihazı   : {device_desc}")

    # 2. Modeli Yükle
    model, class_names, checkpoint = load_trained_model(model_path, device)
    num_classes = len(class_names)

    # 3. Görseli Yükle ve Ön İşlemeden Geçir
    input_tensor = load_and_preprocess_image(image_path).to(device)

    # 4. Çıkarım (torch.inference_mode altında)
    with torch.inference_mode():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    # 5. Skorları Sırala (Büyükten Küçüğe)
    scores = [
        (class_names[i], probabilities[i].item())
        for i in range(num_classes)
    ]
    scores.sort(key=lambda item: item[1], reverse=True)

    top_raw, top_score = scores[0]
    top_display = DISPLAY_NAMES.get(top_raw, top_raw)

    # 6. Sonuçların Gösterimi
    print(f"\n{LINE}")
    print("  Tahmin Sonuçları")
    print(LINE)
    print(f"  🎯 En Olası Yemek : {top_display} ({top_raw})")
    print(f"  📊 Tepe Güven Skoru: %{top_score * 100:.2f}")

    print(f"\n  En Yüksek {top_k} Kategori (Top-{top_k} Softmax Dağılımı):")
    print(f"    {'Sıra':<5} {'Yemek Adı':<22} {'Skor':>9}   {'Dağılım Grafiği'}")
    print(f"    {'-'*5} {'-'*22} {'-'*9}   {'-'*25}")

    for rank, (raw_name, score) in enumerate(scores[:top_k], start=1):
        disp_name = DISPLAY_NAMES.get(raw_name, raw_name)
        bar_len = int(round(score * 25))
        bar = "█" * bar_len + "░" * (25 - bar_len)
        pct_str = f"%{score * 100:>6.2f}"
        print(f"    #{rank:<3} {disp_name:<22} {pct_str:>9}   {bar}")

    # 7. Model Eğitim Bilgisi (Checkpoint'te mevcutsa)
    epoch = checkpoint.get("epoch")
    val_acc = checkpoint.get("val_accuracy")
    macro_f1 = checkpoint.get("best_macro_f1")
    val_loss = checkpoint.get("val_loss")

    if any(v is not None for v in [epoch, val_acc, macro_f1, val_loss]):
        print(f"\n{LINE}")
        print("  Model Eğitim ve Doğrulama Bilgisi (Checkpoint)")
        print(LINE)
        if epoch is not None:
            print(f"    • En İyi Epoch          : {epoch}")
        if macro_f1 is not None:
            print(f"    • Doğrulama Macro-F1    : %{macro_f1 * 100:.2f}")
        if val_acc is not None:
            print(f"    • Doğrulama Doğruluğu   : %{val_acc * 100:.2f}")
        if val_loss is not None:
            print(f"    • Doğrulama Kaybı (Loss): {val_loss:.4f}")

    # 8. Metodolojik Uyarılar ve Kısıtlar
    print(f"\n{LINE}")
    print("  ⚠  ÖNEMLİ METODOLOJİK UYARILAR VE SINIRLILIKLAR")
    print(LINE)
    print(
        "  1. Kalibrasyon Uyarısı:\n"
        "     Yukarıda listelenen yüzdeler Softmax fonksiyonunun normalize çıktısıdır;\n"
        "     doğrudan kalibre edilmiş gerçek doğruluk olasılığı (calibrated confidence)\n"
        "     değildir. Model, daha önce görmediği açılarda veya belirsiz fotoğraflarda\n"
        "     aşırı özgüvenli (overconfident) tahminler üretebilir.\n\n"
        "  2. 25 Sınıflı Kapalı Dünya Varsayımı (Closed-Set Assumption):\n"
        "     Bu model yalnızca eğitildiği 25 Türk yemeği kategorisini tanımaktadır:\n"
        f"     [{', '.join(class_names)}]\n\n"
        "  3. Kategori Dışı (OOD) Yemekler ve Yanlış Atama Riski:\n"
        "     Modelde henüz güvenilir bir OOD (Out-of-Distribution) reddetme mekanizması\n"
        "     bulunmamaktadır. Sisteme 25 sınıf dışındaki yemekler (örneğin pizza, hamburger,\n"
        "     makarna, güveç) veya yemek dışı fotoğraflar verildiğinde model bu görseli\n"
        "     mecburen mevcut 25 sınıftan birine atayacak ve YANLIŞ TAHMİN üretecektir."
    )
    print(f"{DOUBLE_LINE}\n")


# ── Komut Satırı Arayüzü (CLI) ────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NutriAI — 25 Sınıflı MobileNetV3-Small Görsel Tahmin Programı",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Kullanım Örnekleri:\n"
            "  python ml/predict_25class.py --image C:\\fotograflar\\kebap.jpg\n"
            "  python ml/predict_25class.py -i data/test_sample.png\n"
            "  python ml/predict_25class.py -i ornek.webp --model-path ml/models/mobilenetv3_small_25class.pt\n"
            "  python ml/predict_25class.py -i baklava.jpg --top-k 3\n"
        ),
    )
    parser.add_argument(
        "--image",
        "-i",
        type=str,
        required=True,
        help="Tahmin yapılacak yemek fotoğrafının dosya yolu (Desteklenen formatlar: JPG, JPEG, PNG, WEBP)",
    )
    parser.add_argument(
        "--model-path",
        "-m",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help=f"Model checkpoint dosya yolu (Varsayılan: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=5,
        help="Raporlanacak en yüksek olasılıklı sınıf sayısı (Varsayılan: 5)",
    )

    args = parser.parse_args()

    image_path = Path(args.image)
    model_path = Path(args.model_path)

    try:
        predict(
            image_path=image_path,
            model_path=model_path,
            top_k=args.top_k,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n{DOUBLE_LINE}")
        print("  ❌ TAHMİN GERÇEKLEŞTİRİLEMEDİ")
        print(DOUBLE_LINE)
        print(f"  {exc}")
        print(f"{DOUBLE_LINE}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
