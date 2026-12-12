import logging
from typing import Literal

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.models.schemas import (
    FoodAnalysisResponse,
    NutritionCalculationRequest,
    NutritionCalculationResponse,
    NutritionCatalogResponse,
    NutritionErrorResponse,
    NutritionServiceErrorDetail,
    NutritionValidationIssue,
)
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
from app.services.nutrition import (
    FoodNotFoundError,
    InvalidPortionError,
    NutritionCatalogError,
    ProfileNotFoundError,
    calculate_nutrition,
    get_nutrition_info,
    list_foods,
    load_catalog,
)
from app.utils.image_processing import validate_and_process_image

logger = logging.getLogger(__name__)

router = APIRouter()


class NutritionValidationRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await handler(request)
            except RequestValidationError as exc:
                # Ham girdi NaN veya Infinity içerirse JSON hata yanıtına eklenemez.
                detail = [
                    {key: error[key] for key in ("loc", "msg", "type")}
                    for error in exc.errors()
                ]
                raise HTTPException(status_code=422, detail=detail) from exc

        return handle


nutrition_router = APIRouter(route_class=NutritionValidationRoute)

CATALOG_UNAVAILABLE_RESPONSE = {
    "model": NutritionErrorResponse[NutritionServiceErrorDetail[Literal["nutrition_catalog_unavailable"]]],
    "description": "Yerel besin kataloğu okunamadı veya doğrulanamadı.",
}


def _catalog_unavailable() -> HTTPException:
    logger.error("Yerel besin kataloğu okunamadı veya doğrulanamadı.", exc_info=True)
    return HTTPException(
        status_code=500,
        detail={"code": "nutrition_catalog_unavailable", "message": "Besin kataloğuna erişilemiyor."},
    )


@nutrition_router.get(
    "/catalog",
    response_model=NutritionCatalogResponse,
    responses={500: CATALOG_UNAVAILABLE_RESPONSE},
)
def get_nutrition_catalog():
    try:
        catalog = load_catalog()
        foods = list_foods()
    except NutritionCatalogError as exc:
        raise _catalog_unavailable() from exc
    for food in foods:
        for profile in food["profiles"]:
            source = profile["source"]
            profile["source"] = {**catalog["sources"][source["source_id"]], **source}
    return {**catalog, "foods": foods}


@nutrition_router.post(
    "/nutrition/calculate",
    response_model=NutritionCalculationResponse,
    responses={
        400: {
            "model": NutritionErrorResponse[str],
            "description": (
                "İstek gövdesi ayrıştırılamadı. JSON tamsayı ayrıştırma sınırının "
                "aşılması bu kapsamdadır."
            ),
        },
        404: {
            "model": NutritionErrorResponse[
                NutritionServiceErrorDetail[Literal["profile_not_found", "food_not_found"]]
            ],
            "description": "Besin profili veya yemek bulunamadı.",
        },
        422: {
            "model": NutritionErrorResponse[
                list[NutritionValidationIssue] | NutritionServiceErrorDetail[Literal["invalid_portion"]]
            ],
            "description": (
                "İstek doğrulanamadı veya porsiyon gramajı geçersiz. "
                "JSON sözdizimi hataları doğrulama listesi olarak dönebilir."
            ),
        },
        500: CATALOG_UNAVAILABLE_RESPONSE,
    },
)
def calculate_food_nutrition(body: NutritionCalculationRequest):
    try:
        return calculate_nutrition(body.profile_id, body.portion_g)
    except ProfileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "profile_not_found", "message": "Besin profili bulunamadı."},
        ) from exc
    except FoodNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "food_not_found", "message": "Yemek bulunamadı."},
        ) from exc
    except InvalidPortionError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_portion", "message": "Porsiyon gramajı geçersiz."},
        ) from exc
    except NutritionCatalogError as exc:
        raise _catalog_unavailable() from exc


router.include_router(nutrition_router)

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
