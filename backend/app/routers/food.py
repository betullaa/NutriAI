import logging

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.models.schemas import FoodAnalysisResponse, TopPrediction
from app.services.food_classifier import FoodClassifierError
from app.services.food_recognition import recognize_food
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


@router.post("/analyze", response_model=FoodAnalysisResponse)
async def analyze_food(request: Request, image: UploadFile = File(...)):
    """
    Yüklenen yemek fotoğrafını analiz eder ve sınıflandırır.

    İşlem adımları:
    1. Bildirilen dosya türünü kontrol eder.
    2. Dosya boyutunu maksimum 10 MB ile sınırlar.
    3. Görsel bütünlüğünü ve gerçek formatını doğrular.
    4. MobileNetV3-Small modeliyle tahmin üretir.
    5. Model mevcut değilse Ollama servisini kullanır.
    6. Tahmini, durum bilgisini ve besin değeri eşlemesini döndürür.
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

    # 4. Lifespan sırasında yüklenen MobileNet servisini kullan
    classifier = getattr(request.app.state, "food_classifier", None)

    if classifier is not None:
        try:
            # Model çıkarımını event loop'u bloke etmeden çalıştır
            prediction = await run_in_threadpool(
                classifier.predict, result.processed_data
            )

        except FoodClassifierError as fc_err:
            logger.warning("Görsel sınıflandırma hatası: %s", fc_err)
            raise HTTPException(
                status_code=422,
                detail=(
                    "Görsel verisi model tarafından işlenemedi. "
                    "Lütfen geçerli bir yemek fotoğrafı yükleyin."
                ),
            )

        except Exception:
            logger.exception(
                "MobileNetV3 model çıkarımı sırasında beklenmeyen hata oluştu."
            )
            raise HTTPException(
                status_code=500,
                detail=(
                    "Yemek analizi sırasında beklenmeyen bir hata oluştu. "
                    "Lütfen tekrar deneyin."
                ),
            )

        food_name = prediction["predicted_class"]
        display_name = prediction.get("display_name")
        confidence = float(prediction["confidence"])
        energy_score = prediction.get("energy_score")

        top3_raw = prediction.get("top3_predictions", [])
        top3_predictions = [
            TopPrediction(
                rank=item["rank"],
                class_name=item["class_name"],
                display_name=item["display_name"],
                confidence=item["confidence"],
            )
            for item in top3_raw
        ]

        nutrition = get_nutrition_info(food_name)

        message = (
            "Yemek adı yerel 25 sınıflı MobileNetV3-Small modeli "
            "tarafından tahmin edilmiştir. "
            f"Softmax güven puanı (%{confidence * 100:.1f}) "
            "ham model güvenini gösterir; "
            "kalibre edilmiş kesin doğruluk olasılığı değildir. "
            "Besin değerleri henüz analiz edilmemiştir."
        )

        return FoodAnalysisResponse(
            status="predicted",
            source="mobilenet",
            confidence_measured=True,
            is_placeholder=False,
            food_name=food_name,
            display_name=display_name,
            confidence=confidence,
            energy_score=energy_score,
            top3_predictions=top3_predictions,
            message=message,
            **nutrition,
        )

    # 5. MobileNet servisi mevcut değilse Ollama servisini kullan
    logger.warning(
        "FoodClassifierService hazır değil; "
        "alternatif tanıma servisi devreye giriyor."
    )

    try:
        recognition = await recognize_food(result.processed_data)
        rec_status = recognition["status"]

        if rec_status == "predicted":
            clean_food_name = recognition["food_name"].strip()
            nutrition = get_nutrition_info(clean_food_name)
            return FoodAnalysisResponse(
                status="predicted",
                source="ollama",
                confidence_measured=False,
                is_placeholder=False,
                food_name=clean_food_name,
                display_name=clean_food_name,
                confidence=recognition["confidence"],
                energy_score=None,
                top3_predictions=[],
                message=recognition["message"],
                **nutrition,
            )

        if rec_status in ("not_food", "uncertain"):
            return FoodAnalysisResponse(
                status=rec_status,
                source="ollama",
                confidence_measured=False,
                is_placeholder=True,
                food_name=recognition["food_name"],
                display_name=None,
                confidence=recognition["confidence"],
                energy_score=None,
                top3_predictions=[],
                message=recognition["message"],
            )

        return FoodAnalysisResponse(
            status="error",
            source=None,
            confidence_measured=False,
            is_placeholder=True,
            food_name=recognition["food_name"],
            display_name=None,
            confidence=recognition["confidence"],
            energy_score=None,
            top3_predictions=[],
            message=recognition["message"],
        )

    except Exception:
        logger.exception("Yemek tanıma fallback çağrısı sırasında hata oluştu.")
        raise HTTPException(
            status_code=500,
            detail=(
                "Yemek analizi servisi şu anda kullanılamıyor. "
                "Lütfen daha sonra tekrar deneyin."
            ),
        )