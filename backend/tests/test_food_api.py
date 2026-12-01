"""
NutriAI Backend - Yemek Analizi FastAPI Uç Nokta Testleri.

Gerçek MobileNet checkpoint dosyası yüklemeden ve gerçek Ollama ağına bağlanmadan:
1. /health ve / uç noktalarını,
2. Dosya eksikliği, geçersiz MIME, bozuk görsel ve >10 MB dosya 422 doğrulamalarını,
3. mobilenet_only, ollama_only ve varsayılan hybrid çalışma modlarını,
4. Sıralı çağrı düzenini ve her modda beklenen model/besin çağrı sayılarını,
5. S1–S9b karar tablosunun ve OOD kalibrasyon kancasının (None, <, ==, >) davranışını,
6. Bozuk model çıktısı ve geçersiz yapılandırma korumalarını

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


class _ConfigurableClassifier:
    """Özelleştirilebilir sahte MobileNet sınıflandırıcı."""

    def __init__(self, payload: dict | None = None, error: Exception | None = None):
        self.device = "cpu"
        self.num_classes = 25
        self.payload = payload
        self.error = error
        self.calls: list[bytes] = []

    def predict(self, image_bytes: bytes) -> dict:
        self.calls.append(image_bytes)
        if self.error is not None:
            raise self.error
        assert self.payload is not None
        return self.payload

    def cleanup(self) -> None:
        pass


# ── Korunan Mevcut Doğrulama ve Tekil Mod Testleri ───────────────────────────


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
    fake_classifier = _FakeMobileNetClassifier()
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: fake_classifier)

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
    assert len(fake_classifier.calls) == 0
    assert nutrition_calls == []


def test_food_analyze_mobilenet_predicted_skips_ollama_and_calls_nutrition_once(
    monkeypatch,
):
    """
    mobilenet_only modunda MobileNet mevcutken:
    - Yalnızca MobileNet çalışır (Ollama hiç çağrılmaz),
    - source='mobilenet', confidence_measured=True, status='predicted' döner,
    - Besin servisi tam 1 kez çağrılır,
    - İşlenmiş JPEG baytları modele iletilir.
    """
    monkeypatch.setattr(food_router_module.settings, "food_analysis_mode", "mobilenet_only")
    fake_classifier = _FakeMobileNetClassifier()
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: fake_classifier)

    ollama_calls = 0
    nutrition_calls: list[str] = []

    async def fake_recognize(image_data: bytes):
        nonlocal ollama_calls
        ollama_calls += 1
        raise AssertionError("mobilenet_only modunda Ollama çağrılmamalıdır!")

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
    """mobilenet_only modunda MobileNet FoodClassifierError fırlattığında Ollama veya besin servisi çağrılmadan 422 döner."""
    monkeypatch.setattr(food_router_module.settings, "food_analysis_mode", "mobilenet_only")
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
    Hibrit modda MobileNet başlangıçta yokken (S4) Ollama başarılı tahmin üretirse:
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


# ── Aşama 3: Hibrit Mod, Çalışma Modları ve OOD Kancası Entegrasyon Testleri ─


def test_invalid_images_never_invoke_any_model_in_hybrid_mode(monkeypatch):
    """Geçersiz MIME veya bozuk görselde ne Ollama ne MobileNet ne de besin servisi çağrılır."""
    fake_classifier = _FakeMobileNetClassifier()
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: fake_classifier)

    ollama_calls = 0
    nutrition_calls: list[str] = []

    async def fake_recognize(image_data: bytes) -> dict:
        nonlocal ollama_calls
        ollama_calls += 1
        return {}

    monkeypatch.setattr(food_router_module, "recognize_food", fake_recognize)
    monkeypatch.setattr(
        food_router_module,
        "get_nutrition_info",
        lambda name: nutrition_calls.append(name) or {},
    )

    with TestClient(app) as client:
        r1 = client.post(
            "/api/food/analyze",
            files={"image": ("bad.txt", b"metin", "text/plain")},
        )
        r2 = client.post(
            "/api/food/analyze",
            files={"image": ("bad.jpg", b"\xff\xd8\xffbozuk", "image/jpeg")},
        )

    assert r1.status_code == 422
    assert r2.status_code == 422
    assert ollama_calls == 0
    assert len(fake_classifier.calls) == 0
    assert nutrition_calls == []


def test_hybrid_mode_agreement_s6_sequential_calls_and_response(monkeypatch):
    """Varsayılan hybrid modda iki model anlaştığında S6 yanıtı ve sıralı çağrı düzeni oluşur."""
    call_order: list[str] = []

    class _OrderSpyClassifier(_FakeMobileNetClassifier):
        def predict(self, image_bytes: bytes) -> dict:
            call_order.append("mobilenet")
            return super().predict(image_bytes)

    spy_classifier = _OrderSpyClassifier()
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: spy_classifier)

    async def fake_recognize(image_data: bytes) -> dict:
        call_order.append("ollama")
        return {
            "status": "predicted",
            "food_name": "Yaprak Sarması",
            "confidence": 0.0,
            "is_placeholder": False,
            "message": "Ollama tahmini.",
        }

    def spy_nutrition(food_name: str) -> dict:
        call_order.append(f"nutrition:{food_name}")
        return {
            "calories": None,
            "protein": None,
            "carbs": None,
            "fat": None,
            "fiber": None,
        }

    monkeypatch.setattr(food_router_module, "recognize_food", fake_recognize)
    monkeypatch.setattr(food_router_module, "get_nutrition_info", spy_nutrition)

    with TestClient(app) as client:
        response = client.post(
            "/api/food/analyze",
            files={"image": ("sarma.jpg", create_simple_jpeg(), "image/jpeg")},
        )

    assert response.status_code == 200
    data = response.json()

    assert call_order == ["ollama", "mobilenet", "nutrition:yaprak_sarma"]
    assert data["status"] == "predicted"
    assert data["source"] == "hybrid"
    assert data["confidence_measured"] is True
    assert data["is_placeholder"] is False
    assert data["food_name"] == "yaprak_sarma"
    assert data["display_name"] == "Yaprak Sarma"
    assert data["confidence"] == 0.9991
    assert data["energy_score"] == 9.7402
    assert len(data["top3_predictions"]) == 3


@pytest.mark.parametrize(
    ("ollama_status", "expected_source"),
    [
        ("not_food", "ollama"),
        ("uncertain", "ollama"),
        ("error", None),
    ],
)
def test_hybrid_mode_skips_mobilenet_when_ollama_not_predicted(
    monkeypatch,
    ollama_status: str,
    expected_source: str | None,
):
    """
    Varsayılan hybrid modda MobileNet yüklü ve yüksek puan verecek olsa bile,
    Ollama not_food / uncertain / error döndürdüğünde MobileNet 0 kez çağrılır.
    """
    fake_classifier = _FakeMobileNetClassifier()
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: fake_classifier)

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
            "message": f"Test mesajı ({ollama_status})",
        }

    monkeypatch.setattr(food_router_module, "recognize_food", fake_recognize)
    monkeypatch.setattr(
        food_router_module,
        "get_nutrition_info",
        lambda name: nutrition_calls.append(name) or {},
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/food/analyze",
            files={"image": ("fare.jpg", create_simple_jpeg(), "image/jpeg")},
        )

    assert response.status_code == 200
    data = response.json()
    assert ollama_calls == 1
    assert len(fake_classifier.calls) == 0
    assert nutrition_calls == []
    assert data["status"] == ollama_status
    assert data["source"] == expected_source
    assert data["confidence_measured"] is False
    assert data["is_placeholder"] is True
    assert data["top3_predictions"] == []


@pytest.mark.parametrize("ollama_dish", ["Biber Dolması", "Dolma", "Peperonci Pizzası"])
def test_hybrid_mode_uncalibrated_disagreements_return_uncertain(
    monkeypatch,
    ollama_dish: str,
):
    """
    Varsayılan kalibre edilmemiş modda (hybrid_ood_energy_threshold=None):
    - 25 sınıf içi çelişki ('Biber Dolması' vs 'yaprak_sarma' — S7),
    - Genel yemek adı ('Dolma' — S8),
    - Sınıf dışı yemek ('Peperonci Pizzası' — S9a)
    durumlarının tamamında uncertain döner ve besin servisi çağrılmaz.
    """
    fake_classifier = _FakeMobileNetClassifier()
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: fake_classifier)

    ollama_calls = 0
    nutrition_calls: list[str] = []

    async def fake_recognize(image_data: bytes) -> dict:
        nonlocal ollama_calls
        ollama_calls += 1
        return {
            "status": "predicted",
            "food_name": ollama_dish,
            "confidence": 0.0,
            "is_placeholder": False,
            "message": "Ollama tahmini.",
        }

    monkeypatch.setattr(food_router_module, "recognize_food", fake_recognize)
    monkeypatch.setattr(
        food_router_module,
        "get_nutrition_info",
        lambda name: nutrition_calls.append(name) or {},
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/food/analyze",
            files={"image": ("dish.jpg", create_simple_jpeg(), "image/jpeg")},
        )

    assert response.status_code == 200
    data = response.json()
    assert ollama_calls == 1
    assert len(fake_classifier.calls) == 1
    assert nutrition_calls == []
    assert data["status"] == "uncertain"
    assert data["source"] == "hybrid"
    assert data["confidence_measured"] is False
    assert data["confidence"] == 0.0
    assert data["top3_predictions"] == []
    assert data["is_placeholder"] is True


def test_hybrid_mode_calibrated_ood_hook_below_equal_and_above(monkeypatch):
    """
    Açıkça sonlu hybrid_ood_energy_threshold yapılandırıldığında:
    - energy < eşik ise S9b açık küme tahmini döner (ilgisiz puan/top3 aktarılmaz, besin 1 kez çağrılır).
    - energy == eşik ve energy > eşik ise uncertain döner ve besin çağrılmaz.
    """
    borek_payload = {
        "predicted_class": "borek",
        "display_name": "Börek",
        "confidence": 0.7421,
        "energy_score": 3.5745,
        "top3_predictions": [
            {
                "rank": 1,
                "class_name": "borek",
                "display_name": "Börek",
                "confidence": 0.7421,
            },
            {
                "rank": 2,
                "class_name": "gozleme",
                "display_name": "Gözleme",
                "confidence": 0.1512,
            },
            {
                "rank": 3,
                "class_name": "manti",
                "display_name": "Mantı",
                "confidence": 0.0410,
            },
        ],
    }
    fake_classifier = _ConfigurableClassifier(payload=borek_payload)
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: fake_classifier)

    nutrition_calls: list[str] = []

    async def fake_recognize(image_data: bytes) -> dict:
        return {
            "status": "predicted",
            "food_name": "  Peperonci Pizzası  ",
            "confidence": 0.0,
            "is_placeholder": False,
            "message": "Ollama tahmini.",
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

    # 1) Eşiğin altı: energy (3.5745) < threshold (5.0) -> S9b predicted
    monkeypatch.setattr(food_router_module.settings, "hybrid_ood_energy_threshold", 5.0)
    with TestClient(app) as client:
        resp_below = client.post(
            "/api/food/analyze",
            files={"image": ("pizza.jpg", create_simple_jpeg(), "image/jpeg")},
        )

    assert resp_below.status_code == 200
    d1 = resp_below.json()
    assert d1["status"] == "predicted"
    assert d1["source"] == "hybrid"
    assert d1["confidence_measured"] is False
    assert d1["confidence"] == 0.0
    assert d1["food_name"] == "Peperonci Pizzası"
    assert d1["display_name"] == "Peperonci Pizzası"
    assert d1["energy_score"] == 3.5745
    assert d1["top3_predictions"] == []
    assert nutrition_calls == ["Peperonci Pizzası"]

    # 2) Eşitlik: energy (3.5745) == threshold (3.5745) -> uncertain
    nutrition_calls.clear()
    monkeypatch.setattr(
        food_router_module.settings, "hybrid_ood_energy_threshold", 3.5745
    )
    with TestClient(app) as client:
        resp_eq = client.post(
            "/api/food/analyze",
            files={"image": ("pizza.jpg", create_simple_jpeg(), "image/jpeg")},
        )

    assert resp_eq.status_code == 200
    d2 = resp_eq.json()
    assert d2["status"] == "uncertain"
    assert d2["source"] == "hybrid"
    assert nutrition_calls == []

    # 3) Eşiğin üstü: energy (3.5745) > threshold (3.0) -> uncertain
    monkeypatch.setattr(food_router_module.settings, "hybrid_ood_energy_threshold", 3.0)
    with TestClient(app) as client:
        resp_above = client.post(
            "/api/food/analyze",
            files={"image": ("pizza.jpg", create_simple_jpeg(), "image/jpeg")},
        )

    assert resp_above.status_code == 200
    d3 = resp_above.json()
    assert d3["status"] == "uncertain"
    assert d3["source"] == "hybrid"
    assert nutrition_calls == []


def test_hybrid_mode_mobilenet_runtime_or_corrupt_output_returns_s5_error(monkeypatch):
    """Hibrit modda MobileNet bozuk çıktı veya istisna üretirse S5 error döner ve dosya yolu sızmaz."""
    corrupt_classifier = _ConfigurableClassifier(
        payload={"predicted_class": "gecersiz_sinif", "confidence": 0.9}
    )
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: corrupt_classifier)

    nutrition_calls: list[str] = []

    async def fake_recognize(image_data: bytes) -> dict:
        return {
            "status": "predicted",
            "food_name": "Lahmacun",
            "confidence": 0.0,
            "is_placeholder": False,
            "message": "Ollama tahmini.",
        }

    monkeypatch.setattr(food_router_module, "recognize_food", fake_recognize)
    monkeypatch.setattr(
        food_router_module,
        "get_nutrition_info",
        lambda name: nutrition_calls.append(name) or {},
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/food/analyze",
            files={"image": ("lahmacun.jpg", create_simple_jpeg(), "image/jpeg")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "error"
    assert data["source"] is None
    assert data["is_placeholder"] is True
    assert nutrition_calls == []


def test_mobilenet_only_mode_does_not_silently_fallback_to_ollama(monkeypatch):
    """mobilenet_only modunda MobileNet yoksa Ollama çağrılmaz; açık error döner."""
    monkeypatch.setattr(food_router_module.settings, "food_analysis_mode", "mobilenet_only")
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: None)

    ollama_calls = 0
    nutrition_calls: list[str] = []

    async def fake_recognize(image_data: bytes) -> dict:
        nonlocal ollama_calls
        ollama_calls += 1
        raise AssertionError("mobilenet_only modunda Ollama çağrılmamalıdır!")

    monkeypatch.setattr(food_router_module, "recognize_food", fake_recognize)
    monkeypatch.setattr(
        food_router_module,
        "get_nutrition_info",
        lambda name: nutrition_calls.append(name) or {},
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/food/analyze",
            files={"image": ("sarma.jpg", create_simple_jpeg(), "image/jpeg")},
        )

    assert response.status_code == 200
    data = response.json()
    assert ollama_calls == 0
    assert nutrition_calls == []
    assert data["status"] == "error"
    assert data["source"] is None
    assert data["is_placeholder"] is True


def test_ollama_only_mode_skips_loaded_mobilenet(monkeypatch):
    """ollama_only modunda MobileNet yüklü olsa bile 0 kez çağrılır."""
    monkeypatch.setattr(food_router_module.settings, "food_analysis_mode", "ollama_only")
    fake_classifier = _FakeMobileNetClassifier()
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: fake_classifier)

    ollama_calls = 0
    nutrition_calls: list[str] = []

    async def fake_recognize(image_data: bytes) -> dict:
        nonlocal ollama_calls
        ollama_calls += 1
        return {
            "status": "predicted",
            "food_name": "Mercimek Çorbası",
            "confidence": 0.0,
            "is_placeholder": False,
            "message": "Ollama tahmini.",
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

    with TestClient(app) as client:
        response = client.post(
            "/api/food/analyze",
            files={"image": ("corba.jpg", create_simple_jpeg(), "image/jpeg")},
        )

    assert response.status_code == 200
    data = response.json()
    assert len(fake_classifier.calls) == 0
    assert ollama_calls == 1
    assert nutrition_calls == ["Mercimek Çorbası"]
    assert data["status"] == "predicted"
    assert data["source"] == "ollama"
    assert data["confidence_measured"] is False


def test_invalid_runtime_mode_or_nan_threshold_returns_safe_error(monkeypatch):
    """Çalışma zamanında bozuk mod veya NaN eşik verilirse hiçbir model çağrılmadan güvenli error döner."""
    fake_classifier = _FakeMobileNetClassifier()
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: fake_classifier)

    async def _fail_if_called(data: bytes) -> dict:
        raise AssertionError("Geçersiz yapılandırmada Ollama çağrılmamalıdır!")

    monkeypatch.setattr(food_router_module, "recognize_food", _fail_if_called)

    monkeypatch.setattr(food_router_module.settings, "food_analysis_mode", "bozuk_mod")
    with TestClient(app) as client:
        r_mode = client.post(
            "/api/food/analyze",
            files={"image": ("img.jpg", create_simple_jpeg(), "image/jpeg")},
        )
    assert r_mode.status_code == 200
    assert r_mode.json()["status"] == "error"
    assert r_mode.json()["source"] is None
    assert len(fake_classifier.calls) == 0

    monkeypatch.setattr(food_router_module.settings, "food_analysis_mode", "hybrid")
    monkeypatch.setattr(
        food_router_module.settings, "hybrid_ood_energy_threshold", float("nan")
    )
    with TestClient(app) as client:
        r_thr = client.post(
            "/api/food/analyze",
            files={"image": ("img.jpg", create_simple_jpeg(), "image/jpeg")},
        )
    assert r_thr.status_code == 200
    assert r_thr.json()["status"] == "error"
    assert r_thr.json()["source"] is None
    assert len(fake_classifier.calls) == 0


def test_food_analyze_endpoint_sanitizes_sensitive_service_error_details(
    monkeypatch,
    caplog,
):
    """
    /api/food/analyze uç noktasında sahte servis hata mesajındaki dahili yol,
    traceback ve bağlantı/port bilgileri JSON yanıtına sızmaz; sunucu loguna yazılır.
    """
    monkeypatch.setattr(main_module, "FoodClassifierService", lambda: None)
    leaked_raw = (
        r"Traceback (most recent call last): File C:\NutriAI\backend\app\main.py "
        "-> http://127.0.0.1:11434/api/generate [WinError 10061]"
    )

    async def fake_recognize(image_data: bytes) -> dict:
        return {
            "status": "error",
            "food_name": "Tanımlanamadı",
            "confidence": 0.0,
            "is_placeholder": True,
            "message": leaked_raw,
        }

    monkeypatch.setattr(food_router_module, "recognize_food", fake_recognize)

    with caplog.at_level("WARNING"), TestClient(app) as client:
        response = client.post(
            "/api/food/analyze",
            files={"image": ("img.jpg", create_simple_jpeg(), "image/jpeg")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "error"
    assert data["source"] is None
    assert data["is_placeholder"] is True
    assert "Traceback" not in data["message"]
    assert "C:\\" not in data["message"]
    assert "127.0.0.1" not in data["message"]
    assert "11434" not in data["message"]
    assert any("127.0.0.1:11434" in rec.getMessage() for rec in caplog.records)
