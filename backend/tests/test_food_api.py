"""
NutriAI Backend - Yemek Analizi FastAPI Uç Nokta Testleri.

Gerçek MobileNet checkpoint dosyası yüklemeden ve gerçek Ollama ağına bağlanmadan:
1. /health ve / uç noktalarını,
2. Dosya eksikliği, geçersiz MIME, bozuk görsel ve >10 MB dosya 422 doğrulamalarını,
3. Sahte MobileNet ile predicted yanıtını, source='mobilenet' ve confidence_measured=True sözleşmesini,
4. Sahte Ollama ile predicted, not_food, uncertain ve error yanıtlarını,
5. MobileNet varken Ollama'nın hiç çağrılmadığını, yokken tam 1 kez çağrıldığını,
6. get_nutrition_info'nun yalnızca status=='predicted' iken 1 kez çağrıldığını ve
   not_food / uncertain / error durumlarında hiç çağrılmadığını

FastAPI TestClient ve pytest monkeypatch ile deterministik olarak doğrular.
"""

import io
from PIL import Image
from fastapi.testclient import TestClient
import httpx
import pytest

import app.main as main_module
import app.routers.food as food_router_module
import app.services.food_classifier as classifier_module
from app.main import app
from app.services.food_classifier import FoodClassifierError


@pytest.fixture(autouse=True)
def _prevent_real_model_and_network(monkeypatch):
    """
    Testler sırasında gerçek MobileNet checkpoint yüklenmesini ve
    gerçek ağ isteklerini kesin olarak engeller.
    """

    def _forbidden_classifier_init(self, *args, **kwargs):
        raise AssertionError(
            "Test sırasında gerçek FoodClassifierService / checkpoint yüklenmemelidir!"
        )

    async def _forbidden_async_request(self, request):
        raise AssertionError(
            f"Test sırasında gerçek HTTP bağlantısı kurulmamalıdır: {request.url}"
        )

    def _forbidden_sync_request(self, request):
        raise AssertionError(
            f"Test sırasında gerçek senkron HTTP bağlantısı kurulmamalıdır: {request.url}"
        )

    monkeypatch.setattr(
        classifier_module.FoodClassifierService, "__init__", _forbidden_classifier_init
    )
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: None)
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", _forbidden_async_request
    )
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", _forbidden_sync_request
    )


def create_simple_jpeg(width: int = 120, height: int = 80) -> bytes:
    """Bellekte geçerli bir JPEG görseli üretir."""
    img = Image.new("RGB", (width, height), color=(200, 100, 50))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


class _FakeMobileNetClassifier:
    """Gerçek ağırlık yüklemeden MobileNet yanıt sözleşmesini taklit eder."""

    def __init__(self, error: Exception | None = None):
        self.device = "cpu"
        self.num_classes = 25
        self.error = error
        self.calls: list[bytes] = []

    def predict(self, image_bytes: bytes) -> dict:
        self.calls.append(image_bytes)
        if self.error is not None:
            raise self.error
        return {
            "predicted_class": "yaprak_sarma",
            "display_name": "Yaprak Sarma",
            "confidence": 0.9991,
            "energy_score": 9.7402,
            "top3_predictions": [
                {
                    "rank": 1,
                    "class_name": "yaprak_sarma",
                    "display_name": "Yaprak Sarma",
                    "confidence": 0.9991,
                },
                {
                    "rank": 2,
                    "class_name": "biber_dolmasi",
                    "display_name": "Biber Dolması",
                    "confidence": 0.0005,
                },
                {
                    "rank": 3,
                    "class_name": "lahmacun",
                    "display_name": "Lahmacun",
                    "confidence": 0.0002,
                },
            ],
        }

    def cleanup(self) -> None:
        pass


def test_health_check_endpoint():
    """GET /health uç noktasının HTTP 200 döndüğünü doğrular."""
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_root_endpoint():
    """GET / uç noktasının HTTP 200 ve sürüm bilgisini döndüğünü doğrular."""
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"message": "NutriAI API is running", "version": "0.1.0"}


def test_food_analyze_missing_file_returns_422():
    """Dosya gönderilmediğinde HTTP 422 döner."""
    with TestClient(app) as client:
        response = client.post("/api/food/analyze")

    assert response.status_code == 422
    data = response.json()
    assert "detail" in data
    assert any("image" in str(err) for err in data["detail"])


def test_food_analyze_unsupported_mime_type_returns_422():
    """Desteklenmeyen MIME türünde HTTP 422 döner."""
    files = {"image": ("test.txt", b"duz metin", "text/plain")}
    with TestClient(app) as client:
        response = client.post("/api/food/analyze", files=files)

    assert response.status_code == 422
    assert (
        response.json()["detail"]
        == "Desteklenmeyen dosya türü. İzin verilen türler: JPEG, PNG, WebP."
    )


def test_food_analyze_corrupted_image_returns_422():
    """Bozuk görsel baytlarında HTTP 422 döner."""
    files = {"image": ("corrupted.jpg", b"\xff\xd8\xff\xe0bozuk_kesik", "image/jpeg")}
    with TestClient(app) as client:
        response = client.post("/api/food/analyze", files=files)

    assert response.status_code == 422
    detail = response.json()["detail"].lower()
    assert any(
        w in detail
        for w in ["bozuk", "okunamıyor", "tanınamadı", "geçerli bir görsel değil"]
    )


def test_food_analyze_oversized_file_over_10mb_returns_422(monkeypatch):
    """10 MB sınırını aşan dosya model veya besin servisine gitmeden HTTP 422 ile reddedilir."""
    ollama_calls = 0
    nutrition_calls: list[str] = []

    async def fake_recognize(image_data: bytes):
        nonlocal ollama_calls
        ollama_calls += 1
        return {}

    def spy_nutrition(food_name: str) -> dict:
        nutrition_calls.append(food_name)
        return {
            "calories": None,
            "protein": None,
            "carbs": None,
            "fat": None,
            "fiber": None,
        }

    monkeypatch.setattr(food_router_module, "recognize_food", fake_recognize)
    monkeypatch.setattr(food_router_module, "get_nutrition_info", spy_nutrition)

    oversized_bytes = b"\xff\xd8\xff" + (b"0" * (10 * 1024 * 1024))
    files = {"image": ("huge.jpg", oversized_bytes, "image/jpeg")}

    with TestClient(app) as client:
        response = client.post("/api/food/analyze", files=files)

    assert response.status_code == 422
    assert "Maksimum: 10 MB" in response.json()["detail"]
    assert ollama_calls == 0
    assert nutrition_calls == []


def test_food_analyze_mobilenet_predicted_skips_ollama_and_calls_nutrition_once(
    monkeypatch,
):
    """
    MobileNet mevcutken:
    - Yalnızca MobileNet çalışır (Ollama hiç çağrılmaz),
    - source='mobilenet', confidence_measured=True, status='predicted' döner,
    - Besin servisi tam 1 kez çağrılır,
    - İşlenmiş JPEG baytları modele iletilir.
    """
    fake_classifier = _FakeMobileNetClassifier()
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: fake_classifier)

    ollama_calls = 0
    nutrition_calls: list[str] = []

    async def fake_recognize(image_data: bytes):
        nonlocal ollama_calls
        ollama_calls += 1
        raise AssertionError("MobileNet mevcutken Ollama çağrılmamalıdır!")

    def spy_nutrition(food_name: str) -> dict:
        nutrition_calls.append(food_name)
        return {
            "calories": None,
            "protein": None,
            "carbs": None,
            "fat": None,
            "fiber": None,
        }

    monkeypatch.setattr(food_router_module, "recognize_food", fake_recognize)
    monkeypatch.setattr(food_router_module, "get_nutrition_info", spy_nutrition)

    files = {"image": ("sarma.jpg", create_simple_jpeg(), "image/jpeg")}
    with TestClient(app) as client:
        response = client.post("/api/food/analyze", files=files)

    assert response.status_code == 200
    data = response.json()

    assert len(fake_classifier.calls) == 1
    assert fake_classifier.calls[0].startswith(b"\xff\xd8\xff")
    assert ollama_calls == 0
    assert nutrition_calls == ["yaprak_sarma"]

    assert data["status"] == "predicted"
    assert data["source"] == "mobilenet"
    assert data["confidence_measured"] is True
    assert data["is_placeholder"] is False
    assert data["food_name"] == "yaprak_sarma"
    assert data["display_name"] == "Yaprak Sarma"
    assert data["confidence"] == 0.9991
    assert data["energy_score"] == 9.7402
    assert len(data["top3_predictions"]) == 3
    assert data["top3_predictions"][0]["display_name"] == "Yaprak Sarma"
    assert data["calories"] is None
    assert data["protein"] is None
    assert data["carbs"] is None
    assert data["fat"] is None
    assert data["fiber"] is None


def test_food_analyze_mobilenet_classifier_error_returns_422(monkeypatch):
    """MobileNet FoodClassifierError fırlattığında Ollama veya besin servisi çağrılmadan 422 döner."""
    fake_classifier = _FakeMobileNetClassifier(
        error=FoodClassifierError("Geçersiz tensör")
    )
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: fake_classifier)

    ollama_calls = 0
    nutrition_calls: list[str] = []

    async def fake_recognize(image_data: bytes):
        nonlocal ollama_calls
        ollama_calls += 1
        return {}

    monkeypatch.setattr(food_router_module, "recognize_food", fake_recognize)
    monkeypatch.setattr(
        food_router_module,
        "get_nutrition_info",
        lambda name: nutrition_calls.append(name) or {},
    )

    files = {"image": ("food.jpg", create_simple_jpeg(), "image/jpeg")}
    with TestClient(app) as client:
        response = client.post("/api/food/analyze", files=files)

    assert response.status_code == 422
    assert ollama_calls == 0
    assert nutrition_calls == []


def test_food_analyze_ollama_predicted_contract_and_single_calls(monkeypatch):
    """
    MobileNet yokken Ollama başarılı tahmin üretirse:
    - Ollama tam 1 kez çağrılır,
    - Besin servisi tam 1 kez temizlenmiş yemek adıyla çağrılır,
    - source='ollama', confidence_measured=False, confidence=0.0, is_placeholder=False döner,
    - display_name alanına temizlenmiş food_name aktarılır.
    """
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: None)

    ollama_calls = 0
    nutrition_calls: list[str] = []

    async def fake_recognize(image_data: bytes) -> dict:
        nonlocal ollama_calls
        ollama_calls += 1
        assert image_data.startswith(b"\xff\xd8\xff")
        return {
            "status": "predicted",
            "food_name": "  Mercimek Çorbası  ",
            "confidence": 0.0,
            "is_placeholder": False,
            "message": "Yemek adı yerel Ollama modeli tarafından tahmin edilmiştir.",
        }

    def spy_nutrition(food_name: str) -> dict:
        nutrition_calls.append(food_name)
        return {
            "calories": None,
            "protein": None,
            "carbs": None,
            "fat": None,
            "fiber": None,
        }

    monkeypatch.setattr(food_router_module, "recognize_food", fake_recognize)
    monkeypatch.setattr(food_router_module, "get_nutrition_info", spy_nutrition)

    files = {"image": ("corba.jpg", create_simple_jpeg(), "image/jpeg")}
    with TestClient(app) as client:
        response = client.post("/api/food/analyze", files=files)

    assert response.status_code == 200
    data = response.json()

    assert ollama_calls == 1
    assert nutrition_calls == ["Mercimek Çorbası"]

    assert data["status"] == "predicted"
    assert data["source"] == "ollama"
    assert data["confidence_measured"] is False
    assert data["confidence"] == 0.0
    assert data["is_placeholder"] is False
    assert data["food_name"] == "Mercimek Çorbası"
    assert data["display_name"] == "Mercimek Çorbası"
    assert data["energy_score"] is None
    assert data["top3_predictions"] == []
    assert data["calories"] is None
    assert data["protein"] is None
    assert data["carbs"] is None
    assert data["fat"] is None
    assert data["fiber"] is None


@pytest.mark.parametrize(
    ("ollama_status", "expected_source", "ollama_msg"),
    [
        (
            "not_food",
            "ollama",
            "Model bu görselde yiyecek veya içecek algılamadı.",
        ),
        (
            "uncertain",
            "ollama",
            "Görselin yiyecek veya içecek içerdiği belirlenemedi.",
        ),
        (
            "error",
            None,
            "Ollama servisine bağlanılamadı. Lütfen Ollama'nın çalıştığından emin olun.",
        ),
    ],
)
def test_food_analyze_non_predicted_statuses_skip_nutrition_and_set_contract(
    monkeypatch,
    ollama_status: str,
    expected_source: str | None,
    ollama_msg: str,
):
    """
    not_food, uncertain ve error durumlarında:
    - Ollama 1 kez çağrılır,
    - get_nutrition_info HİÇ çağrılmaz,
    - not_food/uncertain için source='ollama', error için source=None döner,
    - confidence_measured=False, is_placeholder=True, confidence=0.0, top3_predictions=[] döner,
    - Tüm besin alanları null kalır.
    """
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: None)

    ollama_calls = 0
    nutrition_calls: list[str] = []

    async def fake_recognize(image_data: bytes) -> dict:
        nonlocal ollama_calls
        ollama_calls += 1
        return {
            "status": ollama_status,
            "food_name": "Tanımlanamadı",
            "confidence": 0.0,
            "is_placeholder": True,
            "message": ollama_msg,
        }

    def spy_nutrition(food_name: str) -> dict:
        nutrition_calls.append(food_name)
        raise AssertionError(
            f"status={ollama_status} iken get_nutrition_info çağrılmamalıdır!"
        )

    monkeypatch.setattr(food_router_module, "recognize_food", fake_recognize)
    monkeypatch.setattr(food_router_module, "get_nutrition_info", spy_nutrition)

    files = {"image": ("item.jpg", create_simple_jpeg(), "image/jpeg")}
    with TestClient(app) as client:
        response = client.post("/api/food/analyze", files=files)

    assert response.status_code == 200
    data = response.json()

    assert ollama_calls == 1
    assert nutrition_calls == []

    assert data["status"] == ollama_status
    assert data["source"] == expected_source
    assert data["confidence_measured"] is False
    assert data["is_placeholder"] is True
    assert data["confidence"] == 0.0
    assert data["food_name"] == "Tanımlanamadı"
    assert data["display_name"] is None
    assert data["energy_score"] is None
    assert data["top3_predictions"] == []
    assert data["message"] == ollama_msg
    assert data["calories"] is None
    assert data["protein"] is None
    assert data["carbs"] is None
    assert data["fat"] is None
    assert data["fiber"] is None
