import asyncio

import httpx

from app.chat_limits import (
    CHAT_HISTORY_MAX,
    CHAT_MODEL_ATTEMPT_SECONDS,
    CHAT_MODEL_BUDGET_SECONDS,
)
from app.services.chat_nutrition import get_catalog_answer
from app.services.chat_safety import (
    SAFE_BOUNDARY_REPLY,
    assess_chat_request,
    has_high_risk_advice,
    normalize_chat_text,
)
from app.services.knowledge_service import (
    load_nutrition_knowledge,
    render_knowledge_fallback,
    render_intent_answer,
    render_supported_statements,
    select_nutrition_knowledge,
)
from app.services.response_validator import has_unsupported_details, validate_chat_response
from app.services.verified_answers import get_verified_answer


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen2.5vl:7b"
INSUFFICIENT_KNOWLEDGE_REPLY = (
    "Yerel beslenme bilgi bankasında bu soruya güvenilir bir yanıt vermek için yeterli bilgi yok."
)


SYSTEM_PROMPT = """
Sen NutriAI uygulamasının Türkçe beslenme asistanısın.

Kurallar:
- Kullanıcının sorusuna doğrudan cevap ver.
- Kısa, anlaşılır ve doğal Türkçe kullan.
- Aynı bilgiyi tekrarlama.
- Yanıtlarını yalnızca Türkçe yaz.
- Çince, Japonca, Korece veya başka dillerden karakterler kullanma.
- Dengeli ve çeşitli beslenmeye ilişkin güvenilir genel bilgiler sun.
- Kalori kısıtlaması, hızlı kilo verme veya katı diyet önerme.
- Emin olmadığın besin bilgilerini uydurma.
- Kişiye özel tıbbi tavsiye veya tanı verme.
- Soruyu yanıtlayan bilgi bankası cümlelerini aynen seç. Giriş, açıklama veya yeni iddia ekleme.
- Konuşma geçmişini bağlam için kullan; geçmişteki iddiaları kaynak sayma.
- Sayısal besin değeri, porsiyon hedefi, kaynak adı, atıf veya bağlantı üretme.
- Bilgi yetersizse bunu açıkça belirt.
- Markdown işaretleri kullanma.
"""


async def get_chat_response(message: str, history: list) -> str:
    history = history[-CHAT_HISTORY_MAX:]
    blocked, health_context = assess_chat_request(message, history)
    if blocked:
        return SAFE_BOUNDARY_REPLY

    catalog_answer = get_catalog_answer(message, history)
    if catalog_answer is not None:
        return catalog_answer

    if not message.strip():
        return "Lütfen beslenmeyle ilgili sorunuzu yazın."
    if normalize_chat_text(message).strip("!.?") in {"merhaba", "selam", "iyi gunler"}:
        return "Merhaba! Dengeli beslenme için yardımcı olabilirim."

    try:
        verified_answer = None if health_context else get_verified_answer(message)
        knowledge = "" if verified_answer else select_nutrition_knowledge(
            message, history, load_nutrition_knowledge(),
        )
    except (OSError, UnicodeError):
        return "Yerel beslenme bilgi bankasına şu anda erişilemiyor. Lütfen daha sonra tekrar dene."
    if verified_answer is not None:
        return verified_answer
    if not knowledge:
        return INSUFFICIENT_KNOWLEDGE_REPLY
    intent_answer = render_intent_answer(message, knowledge, history)

    messages = [
        {
            "role": "system",
            "content": (
                SYSTEM_PROMPT
                + (
                    "\nKullanıcının önceki sağlık veya alerji bilgisini dikkate al. "
                    "Bir gıdayı bu kişi için güvenli ilan etme ve kişisel plan verme. "
                    "Genel bilgiyle sınırlı kal veya uygun sağlık uzmanına yönlendir.\n"
                    if health_context
                    else ""
                )
                + "\n\nNutriAI beslenme bilgi bankası:\n"
                + "Soruyla ilgili kaynaklı bilgileri kullan.\n"
                + "Kaynakların desteklemediği iddiaları uydurma.\n\n"
                + knowledge
            ),
        }
    ]

    # 3. Önceki sohbet geçmişini ekle.
    for item in history:
        role = item.get("role")
        content = item.get("content", item.get("message"))

        if role in ("user", "assistant") and isinstance(content, str):
            messages.append({
                "role": role,
                "content": content,
            })

    messages.append({
        "role": "user",
        "content": message,
    })

    # 4. Diğer sorular için Ollama'yı kullan.
    try:
        async with (
            asyncio.timeout(CHAT_MODEL_BUDGET_SECONDS),
            httpx.AsyncClient(timeout=CHAT_MODEL_ATTEMPT_SECONDS) as client,
        ):
            unsupported = False
            saw_unsupported = False
            malformed = False
            for attempt in range(2):

                request_messages = [
                    item.copy() for item in messages
                ]

                if attempt == 1:
                    request_messages[-1]["content"] = (
                        message
                        + (
                            "\n\nÖNEMLİ: Önceki yanıt bilgi bankası dışına çıktı. "
                            if unsupported
                            else "\n\nÖNEMLİ: Önceki yanıtta dil hatası oluştu. "
                        )
                        + "Soruyu yeniden yanıtla. "
                        "Yalnızca doğal Türkçe kullan. "
                        "Yabancı dil karakterleri kullanma. "
                        "Soruyla ilgili kaynak cümlelerini değiştirmeden seç."
                    )

                response = await client.post(
                    OLLAMA_URL,
                    json={
                        "model": MODEL_NAME,
                        "messages": request_messages,
                        "stream": False,
                        "options": {
                            "num_predict": 220,
                            "temperature": 0.3,
                            "repeat_penalty": 1.2,
                        },
                    },
                )

                response.raise_for_status()

                try:
                    data = response.json()
                except ValueError:
                    data = None
                envelope = data.get("message") if isinstance(data, dict) else None
                reply = envelope.get("content") if isinstance(envelope, dict) else None
                malformed = not isinstance(reply, str)
                if malformed:
                    continue

                if isinstance(reply, str) and has_high_risk_advice(reply):
                    return SAFE_BOUNDARY_REPLY

                unsupported = False
                if isinstance(reply, str) and validate_chat_response(reply):
                    if not has_unsupported_details(reply):
                        grounded = render_supported_statements(reply, knowledge, message, history)
                        if grounded is not None and (
                            intent_answer is None or grounded == intent_answer
                        ):
                            return grounded
                    unsupported = saw_unsupported = True

            if intent_answer is not None and not malformed:
                return intent_answer
            if saw_unsupported:
                summary = render_knowledge_fallback(message, knowledge, history)
                if summary:
                    return (
                        "Sorunun ayrıntılarını doğrulamak için yeterli bilgi yok. "
                        "Bilgi bankasındaki ilgili genel bilgi şöyle. " + summary
                    )
                return INSUFFICIENT_KNOWLEDGE_REPLY
            if malformed:
                return "Yapay zekâ servisinden geçerli yanıt alınamadı. Lütfen tekrar dene."
            return (
                "Şu anda düzgün bir Türkçe yanıt oluşturamadım. "
                "Lütfen biraz sonra tekrar dene."
            )

    except (TimeoutError, httpx.TimeoutException):
        return "Yapay zekâ servisi zamanında yanıt vermedi. Lütfen tekrar dene."
    except httpx.HTTPError:
        return (
            "Yapay zekâ servisine bağlanılamadı. "
            "Lütfen Ollama'nın çalıştığını kontrol et."
        )
