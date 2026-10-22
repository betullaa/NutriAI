"""
NutriAI — 25 Sınıflı Yemek Sınıflandırma ve Güven/Enerji Servisi
================================================================
Bu servis, eğitilmiş MobileNetV3-Small (TurkishFoods-25) modelini belleğe
yükler ve gelen yemek görselleri üzerinde kapalı uçlu (closed-set) çıkarım yapar.

Temel Özellikler:
  1. Tek Seferlik Yükleme ve Bellek Kalıcılığı:
     - Model checkpoint'i sunucu başlatıldığında veya ilk çağrıda bir kez yüklenir,
       'eval' moduna alınır ve her yeni istekte modelin tekrar tekrar diskten
       yüklenmesi önlenir.
  2. Donanım Esnekliği (CUDA & CPU):
     - CUDA mevcutsa GPU'yu, aksi halde CPU'yu otomatik seçer; istenirse elle
       cihaz belirtilebilir.
  3. Güvenli Mimari İnşası:
     - Model mimarisi sıfırdan oluşturulur ('weights=None'); internetten ağırlık indirilmez.
     - Checkpoint içerisindeki 'class_names' listesi alfabetik 25 sınıfla birebir doğrulanır.
  4. Deterministik Ön İşleme (Eval Transforms):
     - Görseller eğitim ve değerlendirmedeki dönüşüm adımlarıyla işlenir:
       Resize(256) -> CenterCrop(224) -> ToTensor() -> ImageNet Normalize.
  5. Skorlar ve Belirsizlik Ölçümleri:
     - Top-1 tahmin edilen sınıf ve kullanıcı dostu Türkçe adı
     - Top-3 tahminler ve Softmax tepe olasılıkları (MSP)
     - LogSumExp Enerji Skoru (Energy Score, T=1, OOD/belirsizlik analizi için)
  6. Metodolojik Uyarı:
     - Softmax skorları kalibre edilmiş gerçek doğruluk olasılığı değildir;
       modelin bağıl güvenini temsil eder.
     - Energy skoru henüz kalıcı bir OOD reddetme eşiğine tabi tutulmamıştır;
       sadece analiz ve izleme amacıyla sunulur.
"""

from io import BytesIO
import logging
from pathlib import Path
from typing import Any, Union

from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

logger = logging.getLogger(__name__)

# ── Sabitler ve Yollar ────────────────────────────────────────────────────────

# Proje kökü: backend/app/services -> app -> backend -> NutriAI
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "mobilenetv3_small_25class.pt"

IMAGE_SIZE = 224
CROP_SIZE = 256

# Modelimizin 25 Sınıf Listesi (Sabit alfabetik sıra)
EXPECTED_25_CLASSES = [
    "asure", "baklava", "biber_dolmasi", "borek", "cig_kofte",
    "enginar", "et_sote", "gozleme", "hamsi", "hunkar_begendi",
    "icli_kofte", "ispanak", "izmir_kofte", "karniyarik", "kebap",
    "kisir", "kuru_fasulye", "lahmacun", "lokum", "manti",
    "mucver", "pirinc_pilavi", "simit", "taze_fasulye", "yaprak_sarma",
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

# ImageNet Normalizasyon Sabitleri
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ── Özel İstisnalar ───────────────────────────────────────────────────────────


class FoodClassifierError(Exception):
    """Yemek sınıflandırma servisi temel istisnası."""
    pass


class ModelNotFoundError(FoodClassifierError):
    """Model checkpoint dosyası bulunamadığında fırlatılır."""
    pass


class InvalidImageError(FoodClassifierError):
    """Görsel verisi bozuk veya okunamadığında fırlatılır."""
    pass


# ── Sınıflandırma Servis Sınıfı ───────────────────────────────────────────────


class FoodClassifierService:
    """
    25 sınıflı MobileNetV3-Small modelini bellekte tutan ve çıkarım
    yapan servis sınıfı.
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path, None] = None,
        device: Union[str, torch.device, None] = None,
    ):
        """
        Servisi başlatır, uygun cihazı belirler ve checkpoint'i yükler.

        Args:
            checkpoint_path: Model checkpoint (.pt) dosya yolu. Belirtilmezse
                             'ml/models/mobilenetv3_small_25class.pt' kullanılır.
            device: 'cuda', 'cpu' veya torch.device. Belirtilmezse otomatik seçilir.
        """
        self.checkpoint_path = Path(checkpoint_path or DEFAULT_MODEL_PATH).resolve()

        # 1. Cihaz Belirleme
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(
            "FoodClassifierService başlatılıyor (Cihaz: %s, Model: %s)",
            self.device,
            self.checkpoint_path,
        )

        # 2. Ön İşleme Pipeline'ı (Eğitim doğrulama dönüşümleriyle birebir aynı)
        self.eval_transform = transforms.Compose([
            transforms.Resize(CROP_SIZE),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        # 3. Model Yükleme
        self.model, self.class_names, self.checkpoint_meta = self._load_model()
        self.num_classes = len(self.class_names)

        logger.info(
            "FoodClassifierService başarıyla yüklendi (%d sınıf, Doğrulama F1: %s)",
            self.num_classes,
            self.checkpoint_meta.get("best_macro_f1", "N/A"),
        )

    def _load_model(self) -> tuple[nn.Module, list[str], dict[str, Any]]:
        """
        Model checkpoint'ini doğrular, mimariyi 'weights=None' ile kurar
        ve ağırlıkları cihaza yükler.
        """
        if not self.checkpoint_path.is_file():
            raise ModelNotFoundError(
                f"Model checkpoint dosyası bulunamadı:\n  -> {self.checkpoint_path}\n"
                f"Lütfen 'ml/train_25class.py' scripti ile modeli eğitin veya "
                f"doğru checkpoint yolunu belirtin."
            )

        try:
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        except Exception as exc:
            raise FoodClassifierError(
                f"Model checkpoint dosyası okunamadı veya bozuk: {exc}"
            ) from exc

        # Sınıf listesini kontrol et
        class_names = checkpoint.get("class_names")
        if not class_names or not isinstance(class_names, list):
            raise FoodClassifierError(
                "Checkpoint içinde geçerli bir 'class_names' listesi bulunamadı."
            )

        if len(class_names) != len(EXPECTED_25_CLASSES):
            raise FoodClassifierError(
                f"Sınıf sayısı uyuşmazlığı: Checkpoint içinde {len(class_names)} sınıf tanımlı, "
                f"beklenen {len(EXPECTED_25_CLASSES)} sınıftır."
            )

        if set(class_names) != set(EXPECTED_25_CLASSES):
            missing = set(EXPECTED_25_CLASSES) - set(class_names)
            unexpected = set(class_names) - set(EXPECTED_25_CLASSES)
            raise FoodClassifierError(
                f"Checkpoint sınıf kümesi beklenen 25 sınıfla uyuşmuyor!\n"
                f"  Eksik: {sorted(missing)}\n"
                f"  Beklenmeyen: {sorted(unexpected)}"
            )

        # Mimariyi sıfırdan kur (weights=None ile internetten indirme engellenir)
        try:
            model = models.mobilenet_v3_small(weights=None)
        except (AttributeError, TypeError):
            model = models.mobilenet_v3_small(pretrained=False)

        # Son sınıflandırıcı katmanını 25 sınıfa uyarla
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, len(class_names))

        # Ağırlıkları yükle
        state_dict = checkpoint.get("model_state_dict")
        if state_dict is None:
            raise FoodClassifierError("Checkpoint içinde 'model_state_dict' anahtarı bulunamadı.")

        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()

        meta = {
            "epoch": checkpoint.get("epoch"),
            "best_macro_f1": checkpoint.get("best_macro_f1"),
            "val_accuracy": checkpoint.get("val_accuracy"),
            "val_loss": checkpoint.get("val_loss"),
            "arch": checkpoint.get("arch", "mobilenet_v3_small"),
        }

        return model, class_names, meta

    def _prepare_tensor(self, image_input: Union[Image.Image, bytes, str, Path]) -> torch.Tensor:
        """
        Farklı görsel girdilerini (PIL Image, ham bytes veya dosya yolu)
        güvenli biçimde RGB Pillow nesnesine ve normalize edilmiş 4D tensöre dönüştürür.
        """
        pil_img: Image.Image | None = None
        should_close = False

        try:
            if isinstance(image_input, Image.Image):
                pil_img = image_input.convert("RGB")
                should_close = False
            elif isinstance(image_input, bytes):
                pil_img = Image.open(BytesIO(image_input)).convert("RGB")
                should_close = True
            elif isinstance(image_input, (str, Path)):
                img_path = Path(image_input)
                if not img_path.is_file():
                    raise InvalidImageError(f"Görsel dosyası bulunamadı: {img_path}")
                pil_img = Image.open(img_path).convert("RGB")
                should_close = True
            else:
                raise InvalidImageError(
                    f"Desteklenmeyen görsel girdi türü: {type(image_input)}. "
                    f"Beklenen: PIL.Image, bytes veya dosya yolu."
                )

            # Normalizasyon dönüşümü: [3, 224, 224]
            tensor = self.eval_transform(pil_img)
            # Batch boyutu ekle: [1, 3, 224, 224]
            return tensor.unsqueeze(0).to(self.device)

        except Exception as exc:
            if isinstance(exc, InvalidImageError):
                raise
            raise InvalidImageError(f"Görsel işlenemedi veya geçersiz: {exc}") from exc
        finally:
            if should_close and pil_img is not None:
                try:
                    pil_img.close()
                except Exception:
                    pass

    def predict(
        self,
        image_input: Union[Image.Image, bytes, str, Path],
        top_k: int = 3,
    ) -> dict[str, Any]:
        """
        Görsel üzerinde model çıkarımı yapar.

        Args:
            image_input: PIL Image, JPEG/PNG baytları veya görsel dosya yolu.
            top_k: Döndürülecek en yüksek olasılıklı sınıf sayısı (varsayılan: 3).

        Returns:
            Dict:
                - predicted_class (str): En yüksek olasılıklı sınıf kodu (örn. 'lahmacun')
                - display_name (str): Kullanıcı dostu Türkçe yemek adı (örn. 'Lahmacun')
                - confidence (float): Ham Softmax tepe olasılığı (MSP, 0.0 - 1.0)
                - energy_score (float): LogSumExp Enerji Skoru (-Free Energy, T=1)
                - top3_predictions (list): İlk top_k tahminin liste detayları
                - all_raw_softmax (dict): Tüm 25 sınıfın ham Softmax skorları
                - is_calibrated (bool): False (kalibre edilmemiş ham skor uyarısı)
                - device_used (str): Çıkarımın yapıldığı cihaz ('cuda' / 'cpu')
                - message (str): Kullanıcı ve geliştirici için metodolojik bilgilendirme
        """
        tensor = self._prepare_tensor(image_input)

        with torch.inference_mode():
            logits = self.model(tensor)  # [1, 25]

            # 1. Softmax Olasılıkları
            probs = torch.softmax(logits, dim=1)  # [1, 25]
            sorted_probs, sorted_indices = torch.sort(probs, dim=1, descending=True)

            # 2. LogSumExp Enerji Skoru: E_score = ln(sum(exp(z_i)))
            energy_score = float(torch.logsumexp(logits, dim=1).item())

        top1_idx = int(sorted_indices[0, 0].item())
        top1_class = self.class_names[top1_idx]
        top1_conf = float(sorted_probs[0, 0].item())

        # Top-K Tahmin Listesi
        k_val = max(1, min(top_k, self.num_classes))
        top_predictions = []
        for rank in range(k_val):
            c_idx = int(sorted_indices[0, rank].item())
            c_name = self.class_names[c_idx]
            c_conf = float(sorted_probs[0, rank].item())
            top_predictions.append({
                "rank": rank + 1,
                "class_name": c_name,
                "display_name": DISPLAY_NAMES.get(c_name, c_name),
                "confidence": round(c_conf, 4),
            })

        # Tüm sınıfların ham skorları
        all_raw_softmax = {
            self.class_names[i]: round(float(probs[0, i].item()), 4)
            for i in range(self.num_classes)
        }

        return {
            "predicted_class": top1_class,
            "display_name": DISPLAY_NAMES.get(top1_class, top1_class),
            "confidence": round(top1_conf, 4),
            "energy_score": round(energy_score, 4),
            "top3_predictions": top_predictions,
            "all_raw_softmax": all_raw_softmax,
            "is_calibrated": False,
            "device_used": str(self.device),
            "message": (
                "Yemek tahmini yerel MobileNetV3-Small (25 Sınıf) modeli tarafından üretilmiştir. "
                "Softmax skoru ham model güven puanıdır; kalibre edilmiş kesin doğruluk olasılığı değildir. "
                "Energy skoru belirsizlik/OOD analizi içindir; henüz otomatik reddetme eşiği uygulanmamaktadır."
            ),
        }

    def cleanup(self) -> None:
        """Sunucu kapanışında kaynakları güvenle temizler."""
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


# ── Global Singleton Örneği (FastAPI Entegrasyonu İçin Hazırlık) ──────────────

_food_classifier_instance: FoodClassifierService | None = None


def get_food_classifier_service() -> FoodClassifierService:
    """
    Uygulama genelinde modelin tekrar tekrar yüklenmesini önleyen
    paylaşımlı singleton erişim fonksiyonu.
    """
    global _food_classifier_instance
    if _food_classifier_instance is None:
        _food_classifier_instance = FoodClassifierService()
    return _food_classifier_instance
