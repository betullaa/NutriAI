"""New synthetic question forms; the model transport is mocked."""
import asyncio
import httpx
import pytest

from app.services import chat_assistant


CASES = [
    ("Kasların onarımı için hangi besin öğesi görev alır?", [], ("Protein", "onarımı")),
    ("Bağırsakların düzenli çalışmasına hangi besin bileşeni yardımcı olur?", [], ("Lif", "sindirim")),
    ("Gıda ambalajındaki besin bilgilerini hangi miktara göre okumalıyım?", [], ("referans miktarına",)),
    ("Besin gruplarını çeşitlendirmek vücuda ne sağlar?", [], ("besin öğelerini",)),
    ("Protein ile yağın vücuttaki işlevleri nelerdir?", [], ("onarımı", "hücrelerin")),
    ("Peki bu miktar bana önerilen miktar mı?", [{"role": "user", "content": "Etiketteki porsiyon miktarı ne demek?"}], ("kişisel miktar önerisi değildir",)),
    ("Diyet lifi nereden sağlanabilir?", [], ("baklagiller", "lif")),
    ("Vitamin ve minerallerin anlamı nedir?", [], ("organik", "inorganik")),
]


@pytest.mark.parametrize('question,history,expected', CASES)
def test_new_question_forms_grounded_and_attributed(monkeypatch, question, history, expected):
    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, url, json):
            return httpx.Response(200, request=httpx.Request('POST', url), json={'message': {'content': 'Kaynak dışında bir iddia.'}})
    monkeypatch.setattr(chat_assistant.httpx, 'AsyncClient', Client)
    reply = asyncio.run(chat_assistant.get_chat_response(question, history))
    assert all(value.casefold() in reply.casefold() for value in expected)
    assert 'Kaynak:' in reply
    assert 'yeterli bilgi yok' not in reply
    assert 'Kaynak dışında' not in reply


def test_known_food_nutrition_request_stays_in_catalog_route(monkeypatch):
    class ForbiddenClient:
        def __init__(self, **kwargs):
            pytest.fail('Katalog hesabı için model çağrılmamalı')
    monkeypatch.setattr(chat_assistant.httpx, 'AsyncClient', ForbiddenClient)
    reply = asyncio.run(chat_assistant.get_chat_response('Baklavanın ambalajındaki besin bilgileri nedir?', []))
    assert 'Baklava' in reply and ('gram' in reply or 'profil' in reply)


def test_source_attribution_only_uses_sections_of_returned_statements():
    from app.services.knowledge_service import add_knowledge_sources, load_nutrition_knowledge
    answer = 'Lif, normal sindirim fonksiyonlarının desteklenmesine yardımcı olur.'
    attributed = add_knowledge_sources(answer, load_nutrition_knowledge())
    assert attributed.startswith(answer + '\n\nKaynak:')
    assert 'Bölüm 3:' in attributed and 'Bölüm 2:' not in attributed
    assert add_knowledge_sources('Kaynakta olmayan cümle.', load_nutrition_knowledge()) == 'Kaynakta olmayan cümle.'
