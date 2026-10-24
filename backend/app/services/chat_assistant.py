
import httpx

from app.services.knowledge_service import load_nutrition_knowledge
from app.services.response_validator import validate_chat_response
from app.services.verified_answers import get_verified_answer


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen2.5vl:7b"


SYSTEM_PROMPT = """
Sen NutriAI uygulamasının Türkçe beslenme asistanısın.

Kurallar:
- Kullanıcının sorusuna doğrudan cevap ver.
- İstenen sayıda öneri sun.
- Kısa, anlaşılır ve doğal Türkçe kullan.
- Yanıtlarını yalnızca Türkçe yaz.
- Çince, Japonca, Korece veya başka dillerden karakterler kullanma.
- Dengeli ve çeşitli beslenmeye ilişkin güvenilir genel bilgiler sun.
- Kalori kısıtlaması, hızlı kilo verme veya katı diyet önerme.
- Emin olmadığın besin bilgilerini uydurma.
- Kişiye özel tıbbi tavsiye veya tanı verme.
- Kaynaklarda bulunmayan bilgileri kesinmiş gibi sunma.
- Bilgi yetersizse bunu açıkça belirt.
- Markdown işaretleri kullanma.
"""


async def get_chat_response(message: str, history: list) -> str:

    # 1. Önce hazırlanmış güvenilir yanıtları kontrol et.
    verified_answer = get_verified_answer(message)

    if verified_answer is not None:
        return verified_answer

    # 2. Hazır yanıt yoksa bilgi bankasını yükle.
    knowledge = load_nutrition_knowledge()

    messages = [
        {
            "role": "system",
            "content": (
                SYSTEM_PROMPT
                + "\n\nNutriAI beslenme bilgi bankası:\n"
                + "Soruyla ilgili kaynaklı bilgileri kullan.\n"
                + "Kaynakların desteklemediği iddiaları uydurma.\n\n"
                + knowledge
            ),
        }
    ]

    # 3. Önceki sohbet geçmişini ekle.
    for item in history[-10:]:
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
        async with httpx.AsyncClient(timeout=120.0) as client:

            for attempt in range(2):

                request_messages = [
                    item.copy() for item in messages
                ]

                if attempt == 1:
                    request_messages[-1]["content"] = (
                        message
                        + "\n\nÖNEMLİ: Önceki yanıtta dil hatası oluştu. "
                        "Soruyu yeniden yanıtla. "
                        "Yalnızca doğal Türkçe kullan. "
                        "Yabancı dil karakterleri kullanma. "
                        "Kısa, açık ve kaynaklarla uyumlu cevap ver."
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

                data = response.json()
                reply = data.get("message", {}).get("content", "")

                if (
                    isinstance(reply, str)
                    and validate_chat_response(reply)
                ):
                    return reply.strip()

            return (
                "Şu anda düzgün bir Türkçe yanıt oluşturamadım. "
                "Lütfen biraz sonra tekrar dene."
            )

    except httpx.HTTPError:
        return (
            "Yapay zekâ servisine bağlanılamadı. "
            "Lütfen Ollama'nın çalıştığını kontrol et."
        )
