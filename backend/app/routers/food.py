import logging

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.models.schemas import FoodAnalysisResponse
from app.services.food_classifier import FoodClassifierError
from app.services.food_recognition import recognize_food
from app.services.hybrid_food_analyzer import (
    VALID_ANALYSIS_MODES,
    HybridCalibrationConfig,
    InvalidModelOutputError,
    analyze_food_hybrid,
    analyze_food_ollama_only,
    validate_mobilenet_output,
)
from app.services.nutrition import get_nutrition_info
from app.utils.image_processing import validate_and_process_image

logger = logging.getLogger(__name__)

router = APIRouter()

# İzin verilen dosya türleri ve maksimum boyut
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

# content_type → Pillow format adı eşlemesi
CONTENT_TYPE_TO_PILLOW_FORMAT = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}


def _config_error_response() -> FoodAnalysisResponse:
    """Geçersiz çalışma modu veya kalibrasyon ayarında güvenli hata yanıtı döndürür."""
    return FoodAnalysisResponse(
        status="error",
        source=None,
        confidence_measured=False,
        is_placeholder=True,
        food_name="Tanımlanamadı",
        display_name=None,
        confidence=0.0,
        energy_score=None,
        top3_predictions=[],
        message=(
            "Yemek analizi yapılandırması geçersiz olduğu için işlem "
            "gerçekleştirilemedi."
        ),
    )


@router.post("/analyze", response_model=FoodAnalysisResponse)
async def analyze_food(request: Request, image: UploadFile = File(...)):
    """
    Yüklenen yemek fotoğrafını yapılandırılan çalışma moduna göre analiz eder.

    İşlem adımları:
    1. Bildirilen dosya türünü kontrol eder.
    2. Dosya boyutunu maksimum 10 MB ile sınırlar.
    3. Görsel bütünlüğünü ve gerçek formatını threadpool üzerinde doğrular.
    4. Çalışma moduna göre analiz yapar:
       - 'hybrid' (varsayılan): Sıralı Ollama + MobileNet karar uzlaştırma motoru.
       - 'mobilenet_only': Yalnızca MobileNet (hazır değilse sessizce Ollama'ya geçmez).
       - 'ollama_only': Yalnızca Ollama VLM (MobileNet çalıştırılmaz).
    """
    # 1. Bildirilen dosya türü ön kontrolü
    if image.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=422,
            detail=(
                "Desteklenmeyen dosya türü. "
                "İzin verilen türler: JPEG, PNG, WebP."
            ),
        )

    # 2. En fazla limit + 1 bayt okuyarak dosya boyutunu kontrol et
    size_limit = MAX_FILE_SIZE_BYTES + 1
    image_data = await image.read(size_limit)

    if len(image_data) >= size_limit:
        raise HTTPException(
            status_code=422,
            detail=(
                "Dosya boyutu çok büyük. "
                f"Maksimum: {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
            ),
        )

    # 3. Görsel bütünlüğünü ve gerçek formatını doğrula
    expected_format = CONTENT_TYPE_TO_PILLOW_FORMAT[image.content_type]
    result = await run_in_threadpool(
        validate_and_process_image, image_data, expected_format
    )

    if result.error:
        raise HTTPException(status_code=422, detail=result.error)

    # 4. Çalışma modu ve kalibrasyon kancası doğrulaması
    mode = settings.food_analysis_mode
    if mode not in VALID_ANALYSIS_MODES:
        logger.error("Geçersiz food_analysis_mode değeri: %r", mode)
        return _config_error_response()

    classifier = getattr(request.app.state, "food_classifier", None)

    # Mod A: Sıralı Hibrit Karar Motoru (varsayılan)
    if mode == "hybrid":
        try:
            calibration = HybridCalibrationConfig(
                ood_energy_threshold=settings.hybrid_ood_energy_threshold,
                policy=settings.hybrid_policy,
            )
        except ValueError as cfg_err:
            logger.error("Geçersiz hibrit politika yapılandırması: %s", cfg_err)
            return _config_error_response()
        return await analyze_food_hybrid(
            result.processed_data,
            classifier,
            calibration=calibration,
            recognize_fn=recognize_food,
            nutrition_fn=get_nutrition_info,
        )

    # Mod B: Yalnızca Ollama (kontrollü karşılaştırma)
    if mode == "ollama_only":
        return await analyze_food_ollama_only(
            result.processed_data,
            recognize_fn=recognize_food,
            nutrition_fn=get_nutrition_info,
        )

    # Mod C: Yalnızca MobileNet (kontrollü karşılaştırma / geri dönüş)
    # Bağımsız model karşılaştırmalarının yanıltıcı olmaması için MobileNet
    # mevcut değilse Ollama'ya sessizce geçilmez; açık hata sonucu dönülür.
    if classifier is None:
        logger.warning(
            "mobilenet_only modunda FoodClassifierService mevcut değil; "
            "Ollama'ya geçilmeden açık hata döndürülüyor."
        )
        return FoodAnalysisResponse(
            status="error",
            source=None,
            confidence_measured=False,
            is_placeholder=True,
            food_name="Tanımlanamadı",
            display_name=None,
            confidence=0.0,
            energy_score=None,
            top3_predictions=[],
            message=(
                "MobileNet sınıflandırma servisi hazır olmadığı için "
                "analiz gerçekleştirilemedi."
            ),
        )

    try:
        raw_prediction = await run_in_threadpool(
            classifier.predict, result.processed_data
        )
        validated = validate_mobilenet_output(raw_prediction)
    except FoodClassifierError as fc_err:
        logger.warning("Görsel sınıflandırma hatası: %s", fc_err)
        raise HTTPException(
            status_code=422,
            detail=(
                "Görsel verisi model tarafından işlenemedi. "
                "Lütfen geçerli bir yemek fotoğrafı yükleyin."
            ),
        )
    except (InvalidModelOutputError, Exception):
        logger.exception(
            "MobileNetV3 model çıkarımı veya çıktı doğrulaması sırasında hata oluştu."
        )
        raise HTTPException(
            status_code=500,
            detail=(
                "Yemek analizi sırasında beklenmeyen bir hata oluştu. "
                "Lütfen tekrar deneyin."
            ),
        )

    nutrition = get_nutrition_info(validated.predicted_class)
    message = (
        "Yemek adı yerel 25 sınıflı MobileNetV3-Small modeli "
        "tarafından tahmin edilmiştir. "
        f"Softmax güven puanı (%{validated.confidence * 100:.1f}) "
        "ham model güvenini gösterir; "
        "kalibre edilmiş kesin doğruluk olasılığı değildir. "
        "Besin değerleri henüz analiz edilmemiştir."
    )

    return FoodAnalysisResponse(
        status="predicted",
        source="mobilenet",
        confidence_measured=True,
        is_placeholder=False,
        food_name=validated.predicted_class,
        display_name=validated.display_name,
        confidence=validated.confidence,
        energy_score=validated.energy_score,
        top3_predictions=validated.top3_predictions,
        message=message,
        **nutrition,
    )
