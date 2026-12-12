from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers import food, chat
from app.services.food_classifier import FoodClassifierService, FoodClassifierError
from app.services.hybrid_food_analyzer import HybridCalibrationConfig
from app.services.raw90_rules import ENERGY_THRESHOLD, MIN_RAW_MSP

logger = logging.getLogger(__name__)
diagnostics_logger = logging.getLogger("uvicorn.error.nutriai")


def _log_analysis_settings() -> None:
    mode = settings.food_analysis_mode
    policy = None
    msp = energy = None
    if mode == "hybrid":
        try:
            calibration = HybridCalibrationConfig(
                ood_energy_threshold=settings.hybrid_ood_energy_threshold,
                policy=settings.hybrid_policy,
            )
        except ValueError:
            diagnostics_logger.warning("Analiz yapılandırması: geçersiz hibrit politika yapılandırması.")
            return
        policy = calibration.policy
        if policy == "raw_90":
            msp, energy = MIN_RAW_MSP, ENERGY_THRESHOLD
        else:
            energy = calibration.ood_energy_threshold
    diagnostics_logger.info(
        "Analiz yapılandırması: mode=%s hybrid_policy=%s raw_msp_threshold=%s energy_threshold=%s",
        mode, policy, msp, energy,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI uygulama yaşam döngüsü (lifespan).
    Sunucu başlarken 25 sınıflı MobileNetV3 modelini belleğe bir kez yükler.
    Sunucu kapanırken varsa GPU önbelleğini temizler.
    """
    _log_analysis_settings()
    logger.info("NutriAI başlatılıyor: 25 sınıflı FoodClassifierService yükleniyor...")
    try:
        classifier_service = FoodClassifierService()
        app.state.food_classifier = classifier_service
        logger.info(
            "FoodClassifierService başarıyla app.state üzerine yüklendi (Cihaz: %s, Sınıflar: %d)",
            classifier_service.device,
            classifier_service.num_classes,
        )
    except Exception:
        logger.error(
            "FoodClassifierService başlatılamadı. Uygulama geri dönüş modunda çalışacak."
        )
        app.state.food_classifier = None

    yield

    logger.info("NutriAI kapatılıyor: Kaynaklar temizleniyor...")
    classifier = getattr(app.state, "food_classifier", None)
    if classifier is not None and hasattr(classifier, "cleanup"):
        try:
            classifier.cleanup()
        except Exception:
            logger.warning("Model kaynakları temizlenemedi.")


app = FastAPI(
    title=settings.app_name,
    description="Yemek tanıma ve beslenme asistanı API",
    version="0.1.0",
    debug=settings.debug,
    lifespan=lifespan,
)

# CORS — Yalnızca Flutter web geliştirme sunucusu origin'lerine izin verir.
# Mobil (Android/iOS) ve masaüstü (Windows/macOS/Linux) Flutter istemcileri
# tarayıcı ortamında çalışmadıkları için tarayıcıların uyguladığı CORS
# kısıtlamalarına tabi değildir.
# Bu ayar yalnızca Flutter web (tarayıcı) istemcisi için gereklidir.
ALLOWED_ORIGINS = [
    "http://localhost:8080",   # Flutter web varsayılan (flutter run -d chrome)
    "http://localhost:3000",   # Alternatif geliştirme portu
    "http://localhost:5000",   # Alternatif geliştirme portu
    "http://127.0.0.1:8080",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5000",
]

app.add_middleware(
     CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"^http://(localhost|127\.0\.0\.1):\d+$",
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

# Router'ları bağla
app.include_router(food.router, prefix="/api/food", tags=["Food"])
app.include_router(chat.router, prefix="/api/chat", tags=["Chat"])


@app.get("/")
async def root():
    return {"message": "NutriAI API is running", "version": "0.1.0"}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}
