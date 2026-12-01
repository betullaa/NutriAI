"""
NutriAI Backend - Servis Katmanı Deterministik Birim Testleri.

Gerçek Ollama servisi, ağ bağlantısı, GPU veya model checkpoint dosyası
kullanmadan:
1. app.services.food_recognition.recognize_food yanıt doğrulama ve hata dallarını,
2. app.services.nutrition.get_nutrition_info None makro değerleri sözleşmesini,
3. app.models.schemas.FoodAnalysisResponse yeni source ve confidence_measured
   alanlarının sözleşmesini

httpx.MockTransport ve monkeypatch ile deterministik olarak doğrular.
"""

import asyncio
import base64
import io
import json

import httpx
from PIL import Image
import pytest

import app.services.food_recognition as food_recognition_module
from app.models.schemas import FoodAnalysisResponse, TopPrediction
from app.services.food_recognition import OLLAMA_MODEL, OLLAMA_URL, recognize_food
from app.services.nutrition import get_nutrition_info


@pytest.fixture(autouse=True)
def _block_real_network(monkeypatch):
    """Gerçek ağ isteklerini kesin olarak engeller."""

    async def _forbidden_async_request(self, request):
        raise AssertionError(
            f"Gerçek HTTP isteği yasaktır: {request.method} {request.url}"
        )

    def _forbidden_sync_request(self, request):
        raise AssertionError(
            f"Gerçek senkron HTTP isteği yasaktır: {request.method} {request.url}"
        )

    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", _forbidden_async_request
    )
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", _forbidden_sync_request
    )


def _create_valid_jpeg_bytes(width: int = 32, height: int = 32) -> bytes:
    """Bellekte geçerli bir küçük RGB JPEG görseli üretir."""
    img = Image.new("RGB", (width, height), color=(180, 90, 40))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _run_with_handler(handler, image_bytes: bytes | None = None) -> dict:
    """recognize_food fonksiyonunu verilen MockTransport işleyicisiyle çalıştırır."""
    payload_bytes = image_bytes if image_bytes is not None else _create_valid_jpeg_bytes()

    async def _invoke() -> dict:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as mock_client:
            return await recognize_food(payload_bytes, client=mock_client)

    return asyncio.run(_invoke())


def test_recognize_food_valid_predicted():
    """Geçerli is_food=true ve Türkçe yemek adı yanıtında predicted döner."""
    jpeg_bytes = _create_valid_jpeg_bytes()
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["json"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "response": json.dumps(
                    {"is_food": True, "food_name": "  Mercimek Çorbası  "}
                )
            },
        )

    result = _run_with_handler(handler, image_bytes=jpeg_bytes)

    assert captured["method"] == "POST"
    assert captured["url"] == OLLAMA_URL
    assert captured["json"]["model"] == OLLAMA_MODEL
    assert captured["json"]["stream"] is False
    assert captured["json"]["format"] == "json"
    assert captured["json"]["images"] == [base64.b64encode(jpeg_bytes).decode("utf-8")]

    assert result["status"] == "predicted"
    assert result["food_name"] == "Mercimek Çorbası"
    assert result["confidence"] == 0.0
    assert result["is_placeholder"] is False
    assert "Ollama" in result["message"]


def test_recognize_food_default_client_path(monkeypatch):
    """client=None varsayılan üretim yolunun da sahte istemciyle çalıştığını doğrular."""
    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"response": '{"is_food": true, "food_name": "Kuru Fasulye"}'},
        )

    def fake_client_factory(*args, **kwargs):
        return real_async_client(
            transport=httpx.MockTransport(handler),
            timeout=kwargs.get("timeout", 60.0),
        )

    monkeypatch.setattr(food_recognition_module.httpx, "AsyncClient", fake_client_factory)

    result = asyncio.run(recognize_food(_create_valid_jpeg_bytes()))
    assert result["status"] == "predicted"
    assert result["food_name"] == "Kuru Fasulye"
    assert result["is_placeholder"] is False


def test_recognize_food_not_food():
    """is_food=false ve boş food_name durumunda not_food döner."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"response": '{"is_food": false, "food_name": ""}'},
        )

    result = _run_with_handler(handler)

    assert result["status"] == "not_food"
    assert result["is_placeholder"] is True
    assert result["food_name"] == "Tanımlanamadı"
    assert result["confidence"] == 0.0
    assert "algılamadı" in result["message"]


def test_recognize_food_uncertain_when_is_food_null():
    """is_food=null ve boş food_name durumunda uncertain döner."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"response": '{"is_food": null, "food_name": ""}'},
        )

    result = _run_with_handler(handler)

    assert result["status"] == "uncertain"
    assert result["is_placeholder"] is True
    assert result["food_name"] == "Tanımlanamadı"
    assert result["confidence"] == 0.0
    assert "belirlenemedi" in result["message"]


@pytest.mark.parametrize("empty_name", ["", "   "])
def test_recognize_food_empty_food_name_returns_uncertain(empty_name: str):
    """is_food=true iken yemek adı boşsa uncertain döner."""

    def handler(request: httpx.Request) -> httpx.Response:
        inner = json.dumps({"is_food": True, "food_name": empty_name})
        return httpx.Response(200, json={"response": inner})

    result = _run_with_handler(handler)

    assert result["status"] == "uncertain"
    assert result["is_placeholder"] is True
    assert result["food_name"] == "Tanımlanamadı"


@pytest.mark.parametrize(
    "invalid_name",
    ["Bilinmiyor", "Tanımlanamadı", "yemek adı", "unknown", "null", "n/a", "belirsiz"],
)
def test_recognize_food_invalid_placeholder_names_return_uncertain(invalid_name: str):
    """Geçersiz yer tutucu yemek adlarında uncertain döner."""

    def handler(request: httpx.Request) -> httpx.Response:
        inner = json.dumps({"is_food": True, "food_name": invalid_name})
        return httpx.Response(200, json={"response": inner})

    result = _run_with_handler(handler)

    assert result["status"] == "uncertain"
    assert result["is_placeholder"] is True


@pytest.mark.parametrize("non_string_name", [123, None, ["pilav"], {"name": "pilav"}])
def test_recognize_food_non_string_food_name_returns_error(non_string_name):
    """food_name alanı string değilse error döner."""

    def handler(request: httpx.Request) -> httpx.Response:
        inner = json.dumps({"is_food": True, "food_name": non_string_name})
        return httpx.Response(200, json={"response": inner})

    result = _run_with_handler(handler)

    assert result["status"] == "error"
    assert result["is_placeholder"] is True


def test_recognize_food_name_exceeding_100_chars_returns_error():
    """100 karakteri aşan yemek adı reddedilir; tam 100 karakter kabul edilir."""
    too_long_name = "a" * 101
    exact_limit_name = "b" * 100

    res_long = _run_with_handler(
        lambda req: httpx.Response(
            200,
            json={"response": json.dumps({"is_food": True, "food_name": too_long_name})},
        )
    )
    assert res_long["status"] == "error"
    assert res_long["is_placeholder"] is True
    assert "çok uzun" in res_long["message"]

    res_ok = _run_with_handler(
        lambda req: httpx.Response(
            200,
            json={
                "response": json.dumps(
                    {"is_food": True, "food_name": exact_limit_name}
                )
            },
        )
    )
    assert res_ok["status"] == "predicted"
    assert res_ok["food_name"] == exact_limit_name


@pytest.mark.parametrize("invalid_is_food", ["true", "false", 1, 0, ["true"]])
def test_recognize_food_non_boolean_is_food_returns_error(invalid_is_food):
    """String veya sayı biçimindeki is_food değerleri gerçek boolean sayılmaz."""

    def handler(request: httpx.Request) -> httpx.Response:
        inner = json.dumps({"is_food": invalid_is_food, "food_name": "Menemen"})
        return httpx.Response(200, json={"response": inner})

    result = _run_with_handler(handler)

    assert result["status"] == "error"
    assert result["is_placeholder"] is True
    assert "is_food alanı geçersiz" in result["message"]


@pytest.mark.parametrize("is_food_val", [False, None])
def test_recognize_food_contradictory_fields_return_error(is_food_val):
    """is_food false veya null iken dolu food_name gönderilirse çelişki hatası döner."""

    def handler(request: httpx.Request) -> httpx.Response:
        inner = json.dumps({"is_food": is_food_val, "food_name": "Lahmacun"})
        return httpx.Response(200, json={"response": inner})

    result = _run_with_handler(handler)

    assert result["status"] == "error"
    assert result["is_placeholder"] is True
    assert "çelişkili" in result["message"]


@pytest.mark.parametrize(
    "incomplete_inner",
    [
        '{"is_food": true}',
        '{"food_name": "Pilav"}',
        "{}",
        '["is_food", "food_name"]',
    ],
)
def test_recognize_food_missing_json_fields_returns_error(incomplete_inner: str):
    """Gerekli is_food veya food_name alanı eksikse error döner."""
    result = _run_with_handler(
        lambda req: httpx.Response(200, json={"response": incomplete_inner})
    )

    assert result["status"] == "error"
    assert result["is_placeholder"] is True


@pytest.mark.parametrize("bad_inner", ["{bozuk_json", "   ", ""])
def test_recognize_food_malformed_or_empty_inner_json_returns_error(bad_inner: str):
    """Modelin response metni boş veya bozuk JSON ise error döner."""
    result = _run_with_handler(
        lambda req: httpx.Response(200, json={"response": bad_inner})
    )

    assert result["status"] == "error"
    assert result["is_placeholder"] is True


def test_recognize_food_malformed_outer_json_returns_error():
    """Ollama üst HTTP yanıtı geçerli JSON değilse error döner."""
    result = _run_with_handler(
        lambda req: httpx.Response(
            200,
            content=b"<html>Gateway Invalid Body</html>",
            headers={"content-type": "text/html"},
        )
    )

    assert result["status"] == "error"
    assert result["is_placeholder"] is True
    assert "geçerli JSON" in result["message"]


@pytest.mark.parametrize(
    "invalid_top_payload",
    [
        [1, 2, 3],
        {},
        {"response": None},
        {"response": 42},
        {"response": {"is_food": True}},
    ],
)
def test_recognize_food_invalid_outer_structure_returns_error(invalid_top_payload):
    """Üst yanıt sözlük değilse veya response alanı string değilse error döner."""
    result = _run_with_handler(
        lambda req: httpx.Response(200, json=invalid_top_payload)
    )

    assert result["status"] == "error"
    assert result["is_placeholder"] is True


def test_recognize_food_http_404_and_500_return_error():
    """Ollama HTTP 404 ve 500 durumlarında açıklayıcı error yanıtı döner."""
    res_404 = _run_with_handler(lambda req: httpx.Response(404, json={"error": "not found"}))
    assert res_404["status"] == "error"
    assert res_404["is_placeholder"] is True
    assert OLLAMA_MODEL in res_404["message"]

    res_500 = _run_with_handler(lambda req: httpx.Response(500, text="Server Error"))
    assert res_500["status"] == "error"
    assert res_500["is_placeholder"] is True
    assert "500" in res_500["message"]


def test_recognize_food_connect_error_returns_error():
    """Ollama bağlantı hatasında (ConnectError) error döner."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    result = _run_with_handler(handler)

    assert result["status"] == "error"
    assert result["is_placeholder"] is True
    assert "bağlanılamadı" in result["message"]


def test_recognize_food_timeout_returns_error():
    """Ollama zaman aşımında (TimeoutException) error döner."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Read timed out", request=request)

    result = _run_with_handler(handler)

    assert result["status"] == "error"
    assert result["is_placeholder"] is True
    assert "zaman aşımına" in result["message"]


def test_nutrition_info_returns_none_macros():
    """get_nutrition_info mevcut aşamada tüm besin alanlarını None döndürür."""
    result = get_nutrition_info("Yaprak Sarma")

    assert result == {
        "calories": None,
        "protein": None,
        "carbs": None,
        "fat": None,
        "fiber": None,
    }


def test_food_analysis_response_schema_source_and_confidence_measured():
    """Yeni source ve confidence_measured alanlarının varsayılanları ve şema açıklamaları doğrulanır."""
    default_resp = FoodAnalysisResponse(
        food_name="Tanımlanamadı",
        confidence=0.0,
        is_placeholder=True,
    )
    assert default_resp.source is None
    assert default_resp.confidence_measured is False
    assert default_resp.calories is None

    mobilenet_resp = FoodAnalysisResponse(
        status="predicted",
        source="mobilenet",
        confidence_measured=True,
        is_placeholder=False,
        food_name="yaprak_sarma",
        display_name="Yaprak Sarma",
        confidence=0.9991,
        energy_score=9.7402,
        top3_predictions=[
            TopPrediction(
                rank=1,
                class_name="yaprak_sarma",
                display_name="Yaprak Sarma",
                confidence=0.9991,
            )
        ],
        message="Test mesajı",
    )
    dumped = mobilenet_resp.model_dump()
    assert dumped["source"] == "mobilenet"
    assert dumped["confidence_measured"] is True
    assert dumped["confidence"] == 0.9991

    # Şema açıklamasında ham puan ile kalibre edilmiş doğruluk ayrımı yer almalıdır
    cm_desc = FoodAnalysisResponse.model_fields["confidence_measured"].description or ""
    assert "kalibre" in cm_desc.lower()
