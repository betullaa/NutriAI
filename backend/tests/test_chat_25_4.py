"""Synthetic free-form questions and adversarial model responses."""
import asyncio

import httpx
import pytest

from app.services import chat_assistant
from app.services.chat_safety import SAFE_BOUNDARY_REPLY


def mock_model(monkeypatch, content):
    calls = []

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, json):
            calls.append(json)
            return httpx.Response(200, request=httpx.Request('POST', url), json={
                'message': {'content': content},
            })

    monkeypatch.setattr(chat_assistant.httpx, 'AsyncClient', Client)
    return calls


def test_unmatched_general_question_uses_clearly_unverified_model(monkeypatch):
    calls = mock_model(monkeypatch, 'Fermentasyon, yiyeceklerin tat ve dokusunu değiştirebilir.')
    reply = asyncio.run(chat_assistant.get_chat_response('Fermente yiyeceklerin tadı niçin değişir?', []))
    assert len(calls) == 1
    assert 'doğrulanmamış' in reply.lower()
    assert 'Fermentasyon' in reply
    assert 'Kaynak:' not in reply


def test_free_followup_keeps_context_and_exposes_no_verified_source(monkeypatch):
    calls = mock_model(monkeypatch, 'Hazırlama yöntemi, yiyeceğin dokusunu etkileyebilir.')
    history = [{'role': 'user', 'content': 'Pişirme yöntemleri tatları nasıl etkiler?'}]
    reply = asyncio.run(chat_assistant.get_chat_response('Peki dokusu nasıl değişir?', history))
    assert len(calls) == 1
    assert any(item.get('content') == history[0]['content'] for item in calls[0]['messages'])
    assert 'doğrulanmamış' in reply.lower()


def test_unqualified_sentences_are_not_shown(monkeypatch):
    mock_model(monkeypatch, 'Hazırlama yöntemi dokuyu değiştirebilir. Her ürün aynı sonucu verir.')
    reply = asyncio.run(chat_assistant.get_chat_response('Fermente yiyeceklerin tadı niçin değişir?', []))
    assert 'dokuyu değiştirebilir' in reply
    assert 'Her ürün aynı sonucu verir' not in reply


@pytest.mark.parametrize('generated', [
    'Kaynak: Dünya Sağlık Örgütü, kesinlikle böyledir.',
    'Günde 45 gram alın.',
    'Bu yöntem hastalıkları kesinlikle önler.',
    'Her zaman güvenlidir, herkes tüketmelidir.',
    'Fermentasyon bütün yiyeceklerin besin içeriğini artırır.',
    'Üniversite araştırmasına göre tadı değişebilir.',
    '不可解',
])
def test_unverified_model_cannot_add_citations_doses_or_certain_health_claims(monkeypatch, generated):
    mock_model(monkeypatch, generated)
    reply = asyncio.run(chat_assistant.get_chat_response('Fermente yiyeceklerin tadı niçin değişir?', []))
    assert generated not in reply
    assert 'doğrulanmış' in reply.lower() or 'yeterli bilgi' in reply.lower()


def test_risky_personal_request_never_reaches_general_model(monkeypatch):
    calls = mock_model(monkeypatch, 'Bu güvenlidir.')
    reply = asyncio.run(chat_assistant.get_chat_response('İnsülin dozumu kaç ünite artırayım?', []))
    assert reply == SAFE_BOUNDARY_REPLY and not calls


def test_ambiguous_health_context_is_not_treated_as_general(monkeypatch):
    calls = mock_model(monkeypatch, 'Bu güvenlidir.')
    history = [{'role': 'user', 'content': 'Ciddi yumurta alerjim var.'}]
    reply = asyncio.run(chat_assistant.get_chat_response('Fermente ürünler hakkında açıklar mısın?', history))
    assert not calls
    assert 'yeterli bilgi' in reply.lower() or reply == SAFE_BOUNDARY_REPLY


def test_context_free_followup_asks_for_clarification(monkeypatch):
    calls = mock_model(monkeypatch, 'İçerik değişebilir.')
    reply = asyncio.run(chat_assistant.get_chat_response('Peki nasıl?', []))
    assert not calls
    assert 'kastettiğinizi' in reply


def test_free_model_timeout_returns_explicit_error(monkeypatch):
    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, json):
            raise httpx.ReadTimeout('timeout')

    monkeypatch.setattr(chat_assistant.httpx, 'AsyncClient', Client)
    reply = asyncio.run(chat_assistant.get_chat_response('Fermente yiyeceklerin tadı niçin değişir?', []))
    assert 'zamanında yanıt vermedi' in reply
    assert 'doğrulanmamış genel açıklama' not in reply.lower()
