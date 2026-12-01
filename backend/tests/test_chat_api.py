"""
NutriAI Backend - Sohbet API'si ve Asistan Servisi Deterministik Testleri.

Sohbet üretim kodlarını (chat_assistant.py, chat.py) değiştirmeden,
gerçek Ollama bağlantısı kurmadan ve gerçek model checkpoint yüklemeden:
1. POST /api/chat/send uç noktasının minimal, geçmişli (history) ve boş mesaj akışlarını,
2. Gövdesiz istek, eksik message, geçersiz role ('system') ve geçersiz history türü 422 doğrulamalarını,
3. Hazırlanmış güvenilir beslenme cevaplarını (mercimek / yumurta protein soruları — Ollama çağrılmaz),
4. Yerel model (qwen2.5vl:7b) yanıt akışını, yabancı dil karakteri (CJK) doğrulama/yeniden deneme
   mekanizmasını ve bağlantı hatası geri dönüşünü

httpx.MockTransport, monkeypatch ve FastAPI TestClient ile deterministik olarak doğrular.
"""

import asyncio
import json

from fastapi.testclient import TestClient
import httpx
import pytest

import app.main as main_module
import app.services.chat_assistant as chat_assistant_module
import app.services.food_classifier as classifier_module
from app.main import app
from app.services.chat_assistant import MODEL_NAME, OLLAMA_URL, get_chat_response


@pytest.fixture(autouse=True)
def _prevent_real_model_and_network(monkeypatch):
    """Gerçek MobileNet yüklenmesini ve gerçek HTTP bağlantılarını engeller."""

    def _forbidden_classifier_init(self, *args, **kwargs):
        raise AssertionError(
            "Sohbet testlerinde gerçek FoodClassifierService yüklenmemelidir!"
        )

    async def _forbidden_async_request(self, request):
        raise AssertionError(
            f"Sohbet testlerinde gerçek HTTP isteği yasaktır: {request.url}"
        )

    def _forbidden_sync_request(self, request):
        raise AssertionError(
            f"Sohbet testlerinde gerçek senkron HTTP isteği yasaktır: {request.url}"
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


def _install_mock_ollama_chat(monkeypatch, handler):
    """chat_assistant içindeki httpx.AsyncClient çağrısını MockTransport'a bağlar."""
    real_async_client = httpx.AsyncClient

    def fake_client_factory(*args, **kwargs):
        return real_async_client(
            transport=httpx.MockTransport(handler),
            timeout=kwargs.get("timeout", 120.0),
        )

    monkeypatch.setattr(chat_assistant_module.httpx, "AsyncClient", fake_client_factory)


def test_chat_send_success_minimal(monkeypatch):
    """Yalnızca geçerli message gönderildiğinde HTTP 200 ve sahte model yanıtı döner."""
    ollama_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal ollama_calls
        ollama_calls += 1
        assert str(request.url) == OLLAMA_URL
        return httpx.Response(
            200,
            json={"message": {"content": "Merhaba! Dengeli beslenme için yardımcı olabilirim."}},
        )

    _install_mock_ollama_chat(monkeypatch, handler)

    with TestClient(app) as client:
        response = client.post("/api/chat/send", json={"message": "Merhaba"})

    assert response.status_code == 200
    data = response.json()
    assert ollama_calls == 1
    assert data == {"reply": "Merhaba! Dengeli beslenme için yardımcı olabilirim."}


def test_chat_send_success_with_history(monkeypatch):
    """Geçerli user ve assistant geçmişiyle istek atıldığında geçmişin modele iletildiği doğrulanır."""
    captured_payload: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": "Gün boyunca düzenli aralıklarla su tüketmeye özen gösterebilirsiniz."
                }
            },
        )

    _install_mock_ollama_chat(monkeypatch, handler)

    payload = {
        "message": "Günde ne kadar su içmeliyim?",
        "history": [
            {"role": "user", "content": "Merhaba, beslenme tavsiyesi alabilir miyim?"},
            {"role": "assistant", "content": "Elbette! Size nasıl yardımcı olabilirim?"},
        ],
    }
    with TestClient(app) as client:
        response = client.post("/api/chat/send", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert len(data["reply"].strip()) > 0

    assert captured_payload["model"] == MODEL_NAME
    assert captured_payload["stream"] is False
    messages = captured_payload["messages"]
    assert messages[0]["role"] == "system"
    assert "NutriAI beslenme bilgi bankası" in messages[0]["content"]
    assert messages[1] == {
        "role": "user",
        "content": "Merhaba, beslenme tavsiyesi alabilir miyim?",
    }
    assert messages[2] == {
        "role": "assistant",
        "content": "Elbette! Size nasıl yardımcı olabilirim?",
    }
    assert messages[3] == {"role": "user", "content": "Günde ne kadar su içmeliyim?"}


def test_chat_send_verified_answer_skips_ollama(monkeypatch):
    """Hazırlanmış protein sorusunda Ollama hiç çağrılmadan bilgi bankası yanıtı döner."""
    ollama_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal ollama_calls
        ollama_calls += 1
        raise AssertionError("Hazırlanmış cevaplarda Ollama çağrılmamalıdır!")

    _install_mock_ollama_chat(monkeypatch, handler)

    with TestClient(app) as client:
        response = client.post(
            "/api/chat/send",
            json={"message": "Mercimek ve yumurta protein kaynağı mıdır?"},
        )

    assert response.status_code == 200
    reply = response.json()["reply"]
    assert ollama_calls == 0
    assert "Mercimek: Bitkisel protein kaynağı" in reply
    assert "Yumurta: Hayvansal protein kaynağıdır." in reply
    assert "Bölüm 2 - Protein kaynakları" in reply


def test_chat_send_missing_body_returns_422():
    """İstek gövdesi gönderilmediğinde HTTP 422 döner."""
    with TestClient(app) as client:
        response = client.post("/api/chat/send")

    assert response.status_code == 422
    assert "detail" in response.json()


def test_chat_send_missing_message_returns_422():
    """Zorunlu message alanı eksik olduğunda HTTP 422 döner."""
    with TestClient(app) as client:
        response = client.post("/api/chat/send", json={"history": []})

    assert response.status_code == 422
    data = response.json()
    assert "detail" in data
    assert any("message" in str(err) for err in data["detail"])


def test_chat_send_invalid_role_in_history_returns_422():
    """history içinde izin verilmeyen 'system' rolü gönderildiğinde HTTP 422 döner."""
    payload = {
        "message": "Test sorusu",
        "history": [{"role": "system", "content": "Sistem promptu buraya gelemez"}],
    }
    with TestClient(app) as client:
        response = client.post("/api/chat/send", json=payload)

    assert response.status_code == 422
    assert "detail" in response.json()


def test_chat_send_invalid_history_type_returns_422():
    """history alanına liste yerine string gönderildiğinde HTTP 422 döner."""
    payload = {"message": "Test sorusu", "history": "gecersiz_gecmis_metni"}
    with TestClient(app) as client:
        response = client.post("/api/chat/send", json=payload)

    assert response.status_code == 422
    assert "detail" in response.json()


def test_chat_send_empty_message_current_behavior(monkeypatch):
    """Mevcut ChatRequest şemasında boş string message HTTP 200 ile işlenir."""
    _install_mock_ollama_chat(
        monkeypatch,
        lambda req: httpx.Response(
            200,
            json={"message": {"content": "Lütfen beslenmeyle ilgili sorunuzu yazın."}},
        ),
    )

    with TestClient(app) as client:
        response = client.post("/api/chat/send", json={"message": ""})

    assert response.status_code == 200
    assert response.json()["reply"] == "Lütfen beslenmeyle ilgili sorunuzu yazın."


def test_chat_assistant_verified_answer_single_foods(monkeypatch):
    """get_chat_response tekil mercimek ve yumurta protein sorularını Ollama'sız yanıtlar."""
    _install_mock_ollama_chat(
        monkeypatch,
        lambda req: (_ for _ in ()).throw(
            AssertionError("Hazırlanmış cevaplarda Ollama çağrılmamalıdır!")
        ),
    )

    lentil_reply = asyncio.run(get_chat_response("Mercimekte protein var mı?", []))
    assert "Mercimek: Bitkisel protein" in lentil_reply
    assert "Yumurta:" not in lentil_reply

    egg_reply = asyncio.run(get_chat_response("Yumurtada protein bulunur mu?", []))
    assert "Yumurta: Hayvansal protein" in egg_reply
    assert "Mercimek:" not in egg_reply


def test_chat_assistant_retries_on_unexpected_characters_and_succeeds(monkeypatch):
    """İlk yanıtta CJK karakterleri varsa doğrulayıcı reddeder ve 2. denemede Türkçe yanıt döner."""
    attempts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        last_user_msg = body["messages"][-1]["content"]
        attempts.append(last_user_msg)
        if len(attempts) == 1:
            return httpx.Response(
                200,
                json={"message": {"content": "Sebze tüketimi önemlidir 蔬菜"}},
            )
        return httpx.Response(
            200,
            json={"message": {"content": "  Öğünlerde sebze çeşitliliği önemlidir.  "}},
        )

    _install_mock_ollama_chat(monkeypatch, handler)

    reply = asyncio.run(get_chat_response("Sebze tüketimi neden önemli?", []))

    assert len(attempts) == 2
    assert "ÖNEMLİ: Önceki yanıtta dil hatası oluştu." in attempts[1]
    assert reply == "Öğünlerde sebze çeşitliliği önemlidir."


def test_chat_assistant_returns_fallback_after_two_invalid_attempts(monkeypatch):
    """İki denemede de geçersiz (boş veya yabancı karakterli) yanıt gelirse güvenli mesaj döner."""
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(200, json={"message": {"content": "   "}})

    _install_mock_ollama_chat(monkeypatch, handler)

    reply = asyncio.run(get_chat_response("Kahvaltıda ne yenebilir?", []))

    assert call_count == 2
    assert reply == (
        "Şu anda düzgün bir Türkçe yanıt oluşturamadım. "
        "Lütfen biraz sonra tekrar dene."
    )


def test_chat_assistant_connection_error_returns_safe_message(monkeypatch):
    """Ollama bağlantı hatasında kullanıcıya güvenli bağlantı mesajı döner."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    _install_mock_ollama_chat(monkeypatch, handler)

    reply = asyncio.run(get_chat_response("Lifli besinler nelerdir?", []))

    assert reply == (
        "Yapay zekâ servisine bağlanılamadı. "
        "Lütfen Ollama'nın çalıştığını kontrol et."
    )
