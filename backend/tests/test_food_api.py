"""
NutriAI Backend - API Entegrasyon Testleri.

Bu test modülü FastAPI TestClient kullanarak:
1. GET /health sağlık kontrolü uç noktasını,
2. GET / kök durum uç noktasını,
3. POST /api/food/analyze uç noktasının dosya gönderilmeme (missing file) durumunu,
4. Desteklenmeyen MIME türü reddini,
5. Bozuk görsel içeriği reddini,
6. Geçerli bir JPEG görseli ile başarılı analiz akışını ve FoodAnalysisResponse sözleşmesini

gerçek sunucu başlatmadan, bellek içi ASGI transport üzerinden doğrular.
"""

import io
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def create_simple_jpeg(width: int = 100, height: int = 100) -> bytes:
    """Bellekte sentetik küçük bir geçerli JPEG görseli üretir."""
    img = Image.new("RGB", (width, height), color=(200, 100, 50))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def test_health_check_endpoint():
    """GET /health uç noktasının HTTP 200 ve sağlıklı durum döndüğünü doğrular."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_root_endpoint():
    """GET / uç noktasının HTTP 200 ve API çalışma/sürüm mesajı döndüğünü doğrular."""
    response = client.get("/")

    assert response.status_code == 200
    data = response.json()
    assert data == {"message": "NutriAI API is running", "version": "0.1.0"}


def test_food_analyze_missing_file_returns_422():
    """POST /api/food/analyze uç noktasına dosya gönderilmediğinde HTTP 422 döndüğünü doğrular."""
    response = client.post("/api/food/analyze")

    # FastAPI dosya zorunluluğunda (Field required) 422 döner
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data
    # Hata detayında 'image' alanının eksik olduğu belirtilmelidir
    assert any("image" in str(err) for err in data["detail"])


def test_food_analyze_unsupported_mime_type_returns_422():
    """Desteklenmeyen bir MIME türü (örn. text/plain) gönderildiğinde HTTP 422 döndüğünü doğrular."""
    files = {
        "image": ("test.txt", b"Bu bir metin dosyasidir.", "text/plain")
    }

    response = client.post("/api/food/analyze", files=files)

    assert response.status_code == 422
    data = response.json()
    assert data["detail"] == "Desteklenmeyen dosya türü. İzin verilen türler: JPEG, PNG, WebP."


def test_food_analyze_corrupted_image_returns_422():
    """MIME türü JPEG olan ancak içeriği bozuk/okunamayan dosyanın HTTP 422 ile reddedildiğini doğrular."""
    files = {
        "image": ("corrupted.jpg", b"\xff\xd8\xff\xe0bozuk_kesik_icerik", "image/jpeg")
    }

    response = client.post("/api/food/analyze", files=files)

    assert response.status_code == 422
    data = response.json()
    assert "detail" in data
    assert any(
        kelime in data["detail"].lower()
        for kelime in ["bozuk", "okunamıyor", "tanınamadı", "geçerli bir görsel değil"]
    )


def test_food_analyze_valid_jpeg_success():
    """
    Geçerli bir JPEG görseli yüklendiğinde HTTP 200 döndüğünü ve yanıtın
    FoodAnalysisResponse şemasına uygun iskelet verileri içerdiğini doğrular.
    """
    jpeg_bytes = create_simple_jpeg(width=120, height=80)
    files = {
        "image": ("food.jpg", jpeg_bytes, "image/jpeg")
    }

    response = client.post("/api/food/analyze", files=files)

    assert response.status_code == 200
    data = response.json()

    # İskelet sözleşmesi doğrulaması
    assert data["is_placeholder"] is True
    assert data["confidence"] == 0.0
    assert "Tanımlanamadı" in data["food_name"]
    assert "AI entegrasyonu" in data["message"]

    # Besin değerlerinin henüz hesaplanmadığı (null / None) doğrulanır
    assert data["calories"] is None
    assert data["protein"] is None
    assert data["carbs"] is None
    assert data["fat"] is None
    assert data["fiber"] is None
