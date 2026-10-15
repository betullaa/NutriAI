"""
NutriAI Backend - Sohbet API'si ve Asistan Servisi Testleri.

Bu test modülü FastAPI TestClient ve asyncio kullanarak:
1. POST /api/chat/send uç noktasına yalnızca message içeren minimal istek akışını,
2. Geçerli history (user ve assistant) ile başarılı sohbet akışını,
3. Gövdesiz istek gönderiminde HTTP 422 doğrulama hatasını,
4. message alanı eksik olduğunda HTTP 422 doğrulama hatasını,
5. history içinde geçersiz role ("system") gönderildiğinde HTTP 422 hatasını,
6. history alanına liste yerine geçersiz tür (string) gönderildiğinde HTTP 422 hatasını,
7. Boş string message ("") gönderildiğinde mevcut şema davranışını (HTTP 200),
8. get_chat_response() servis fonksiyonunun doğrudan asenkron iskelet sözleşmesini

gerçek sunucu başlatmadan, bellek içi ASGI transport üzerinden doğrular.
"""

import asyncio
from fastapi.testclient import TestClient

from app.main import app
from app.services.chat_assistant import get_chat_response

client = TestClient(app)


def test_chat_send_success_minimal():
    """
    POST /api/chat/send adresine yalnızca geçerli bir mesaj gönderildiğinde
    (history olmadan) HTTP 200 döndüğünü ve yanıtta geçerli bir string reply
    bulunduğunu doğrular.
    """
    response = client.post("/api/chat/send", json={"message": "Merhaba"})

    assert response.status_code == 200
    data = response.json()
    assert "reply" in data
    assert isinstance(data["reply"], str)
    assert len(data["reply"].strip()) > 0


def test_chat_send_success_with_history():
    """
    Geçerli user ve assistant rollerini içeren bir geçmiş (history) listesi ile
    birlikte istek atıldığında HTTP 200 döndüğünü ve yanıt yapısını doğrular.
    """
    payload = {
        "message": "Günde ne kadar su içmeliyim?",
        "history": [
            {"role": "user", "content": "Merhaba, beslenme tavsiyesi alabilir miyim?"},
            {"role": "assistant", "content": "Elbette! Size nasıl yardımcı olabilirim?"},
        ],
    }
    response = client.post("/api/chat/send", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "reply" in data
    assert isinstance(data["reply"], str)
    assert len(data["reply"].strip()) > 0


def test_chat_send_missing_body_returns_422():
    """
    POST /api/chat/send adresine istek gövdesi (body) gönderilmediğinde
    HTTP 422 Unprocessable Entity döndüğünü doğrular.
    """
    response = client.post("/api/chat/send")

    assert response.status_code == 422
    data = response.json()
    assert "detail" in data


def test_chat_send_missing_message_returns_422():
    """
    Zorunlu message alanı gönderilmediğinde (yalnızca history gönderildiğinde)
    HTTP 422 döndüğünü ve hata detayında message alanının belirtildiğini doğrular.
    """
    response = client.post("/api/chat/send", json={"history": []})

    assert response.status_code == 422
    data = response.json()
    assert "detail" in data
    assert any("message" in str(err) for err in data["detail"])


def test_chat_send_invalid_role_in_history_returns_422():
    """
    history içinde izin verilmeyen bir rol (örn. 'system') gönderildiğinde
    Pydantic Literal doğrulamasının devreye girerek HTTP 422 döndürdüğünü doğrular.
    """
    payload = {
        "message": "Test sorusu",
        "history": [
            {"role": "system", "content": "Sistem promptu buraya gelemez"}
        ],
    }
    response = client.post("/api/chat/send", json=payload)

    assert response.status_code == 422
    data = response.json()
    assert "detail" in data


def test_chat_send_invalid_history_type_returns_422():
    """
    history alanına liste yerine geçersiz bir veri türü (string) gönderildiğinde
    HTTP 422 döndüğünü doğrular.
    """
    payload = {
        "message": "Test sorusu",
        "history": "gecersiz_gecmis_metni",
    }
    response = client.post("/api/chat/send", json=payload)

    assert response.status_code == 422
    data = response.json()
    assert "detail" in data


def test_chat_send_empty_message_current_behavior():
    """
    Mevcut ChatRequest şemasında min_length kısıtlaması bulunmadığından,
    boş string mesaj gönderildiğinde sistemin mevcut kontrat gereği HTTP 200
    döndürdüğünü belgeler.
    """
    response = client.post("/api/chat/send", json={"message": ""})

    assert response.status_code == 200
    data = response.json()
    assert "reply" in data
    assert isinstance(data["reply"], str)


def test_chat_assistant_service_placeholder_contract():
    """
    get_chat_response() asenkron fonksiyonunun doğrudan çağrıldığında string bir
    iskelet yanıt döndürdüğünü ve bu yanıtın gerçek AI entegrasyonunun henüz
    yapılandırılmadığını açıkça belirttiğini doğrular.
    """
    reply = asyncio.run(get_chat_response("Herhangi bir soru", []))

    assert isinstance(reply, str)
    assert len(reply.strip()) > 0
    assert "yapılandırılmadı" in reply
    assert "AI entegrasyonu" in reply
