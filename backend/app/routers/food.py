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
    1. Bildirilen dosya türü ön kontrolü (JPEG, PNG, WebP)
    2. Dosya boyutu sınırı (maksimum 10 MB, akış halinde erken tespit)
    3. Pillow ile yapısal bütünlük, gerçek format tespiti ve piksel bombası (25 MP) koruması
    4. 25 sınıflı yerel MobileNetV3-Small modeli ile çıkarım (event loop'u bloke etmeyen threadpool yürütmesi)
    5. Top-1 tahmin, kullanıcı dostu Türkçe ad, ham Softmax (MSP), Top-3 tahminler ve Energy skoru çıktısı
    6. Besin değeri placeholder eşlemesi (model doğrudan besin değeri hesaplamaz)
    """
    # 1. Bildirilen dosya türü ön kontrolü
    if image.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=422,
            detail="Desteklenmeyen dosya türü. "
            "İzin verilen türler: JPEG, PNG, WebP.",
        )

    # 2. Dosya boyutu doğrulaması — akış halinde erken tespit
    #    Dosyanın tamamını belleğe almak yerine en fazla limit + 1 bayt okur.
    #    Eğer tam olarak limit + 1 bayt okunduysa dosya çok büyüktür (10 MB koruması).
    size_limit = MAX_FILE_SIZE_BYTES + 1
    image_data = await image.read(size_limit)
    if len(image_data) >= size_limit:
        raise HTTPException(
            status_code=422,
            detail=f"Dosya boyutu çok büyük. "
            f"Maksimum: {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
        )

    # 3. Görsel bütünlük doğrulaması, güvenlik (decompression bomb) ve işleme
    #    - Pillow verify() ile dosya bütünlüğü kontrol edilir
    #    - Decompression bomb ve aşırı çözünürlük bellek aşımı önlenir
    #    - Pillow ile gerçek format tespit edilir ve bildirilen türle karşılaştırılır
    #    - Bozuk görseller kontrollü hata yanıtına dönüştürülür
    expected_format = CONTENT_TYPE_TO_PILLOW_FORMAT[image.content_type]

    result = validate_and_process_image(image_data, expected_format)
    if result.error:
        raise HTTPException(status_code=422, detail=result.error)

    # 4. 25 Sınıflı Model Servisi ile Çıkarım (FastAPI Lifespan üzerinden)
    classifier = getattr(request.app.state, "food_classifier", None)

    if classifier is not None:
        try:
            # Model çıkarımı CPU/GPU yoğun olduğu için event loop'u bloke etmemesi
            # amacıyla run_in_threadpool ile asenkron arka plan iş parçacığında çalıştırılır.
            prediction = await run_in_threadpool(
                classifier.predict, result.processed_data
            )
        except FoodClassifierError as fc_err:
            logger.warning("Görsel sınıflandırma hatası: %s", fc_err)
            raise HTTPException(
                status_code=422,
                detail="Görsel verisi model tarafından işlenemedi. Lütfen geçerli bir yemek fotoğrafı yükleyin.",
            )
        except Exception:
            logger.exception("MobileNetV3 model çıkarımı sırasında beklenmeyen hata oluştu.")
            # Sunucu iç dosya yolları veya traceback bilgisi istemciye asla sızdırılmaz
            raise HTTPException(
                status_code=500,
                detail="Yemek analizi sırasında beklenmeyen bir hata oluştu. Lütfen tekrar deneyin.",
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
            f"Yemek adı yerel 25 sınıflı MobileNetV3-Small modeli tarafından tahmin edilmiştir. "
            f"Softmax güven puanı (%{confidence * 100:.1f}) ham model güvenini gösterir; "
            f"kalibre edilmiş kesin doğruluk olasılığı değildir. "
            f"Besin değerleri henüz analiz edilmemiştir."
        )

        return FoodAnalysisResponse(
            is_placeholder=False,
            food_name=food_name,
            display_name=display_name,
            confidence=confidence,
            energy_score=energy_score,
            top3_predictions=top3_predictions,
            message=message,
            **nutrition,
        )

    # 5. Fallback Durumu (Model henüz yüklenmediyse veya mevcut değilse)
    logger.warning("FoodClassifierService hazır değil; alternatif tanıma servisi devreye giriyor.")
    try:
        recognition = await recognize_food(result.processed_data)
        nutrition = get_nutrition_info(recognition["food_name"])

        return FoodAnalysisResponse(
            is_placeholder=recognition["is_placeholder"],
            food_name=recognition["food_name"],
            display_name=None,
            confidence=recognition["confidence"],
            energy_score=None,
            top3_predictions=[],
            message=recognition["message"],
            **nutrition,
        )
    except Exception:
        logger.exception("Yemek tanıma fallback çağrısı sırasında hata oluştu.")
        raise HTTPException(
            status_code=500,
            detail="Yemek analizi servisi şu anda kullanılamıyor. Lütfen daha sonra tekrar deneyin.",
        )
