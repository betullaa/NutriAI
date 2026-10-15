from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers import food, chat

app = FastAPI(
    title=settings.app_name,
    description="Yemek tanıma ve beslenme asistanı API",
    version="0.1.0",
    debug=settings.debug,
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
