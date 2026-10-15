import logging

from fastapi import APIRouter, HTTPException, UploadFile, File

from app.services.food_recognition import recognize_food
from app.services.nutrition import get_nutrition_info
from app.models.schemas import FoodAnalysisResponse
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
async def analyze_food(image: UploadFile = File(...)):
    """
    Yüklenen yemek fotoğrafını analiz eder.

    İskelet endpoint — gerçek AI entegrasyonu sonraki aşamada eklenecek.

    Doğrulama kuralları:
    - Dosya türü: JPEG, PNG veya WebP (hem content_type hem gerçek format)
    - Dosya boyutu: Maksimum 10 MB (akış halinde erken tespit)
    - Görsel bütünlüğü: Pillow verify() ve load() ile doğrulanır, bozuk dosyalar reddedilir
    - Decompression bomb ve bellek koruması: Aşırı piksel boyutları kontrollü reddedilir
    - Bildirilen tür ile gerçek format tutarlı olmalıdır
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

    # 4. Servis çağrıları (şu an iskelet)
    recognition = await recognize_food(result.processed_data)
    nutrition = get_nutrition_info(recognition["food_name"])

    return FoodAnalysisResponse(
        is_placeholder=recognition["is_placeholder"],
        food_name=recognition["food_name"],
        confidence=recognition["confidence"],
        message=recognition["message"],
        **nutrition,
    )
