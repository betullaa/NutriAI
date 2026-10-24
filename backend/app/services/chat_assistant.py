
import httpx

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen2.5vl:7b"

SYSTEM_PROMPT = """
Sen NutriAI uygulamasının Türkçe beslenme asistanısın.

Kurallar:
- Kullanıcının sorduğu soruya doğrudan cevap ver.
- Sorulan sayı kadar öneri sun. Örneğin üç öneri istenirse tam üç öneri ver.
- Yanıtların doğal, anlaşılır ve gereksiz tekrarlardan uzak olsun.
- Dengeli beslenme, besin çeşitliliği, düzenli öğünler ve yeterli sıvı tüketimi hakkında güvenilir genel bilgiler ver.
- Kalori kısıtlaması, hızlı kilo verme veya katı diyetler önerme.
- Soruyla ilgisiz öneriler ekleme.
- Emin olmadığın bilgileri kesinmiş gibi sunma.
- Tıbbi tanı koyma veya kişiye özel tedavi önerme.
- Gerektiğinde bir sağlık uzmanına danışılmasını öner.
- Varsayılan olarak kısa ve anlaşılır Türkçe kullan.
- Bütün yanıtlarını yalnızca Türkçe yaz.
- Japonca, Çince veya başka dillerden karakterler kullanma.
- Kullanıcı kısa yanıt istediğinde gereksiz ayrıntılara girme.
- Vitamin, mineral ve besin içerikleri hakkında emin olmadığın bilgileri uydurma.
- Beslenmeyle ilgili sayısal önerileri herkes için geçerli kesin kurallar gibi sunma.
- Yanıtlarında Markdown biçimlendirmesi yerine sade metin kullan.
"""


async def get_chat_response(message: str, history: list) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    for item in history[-10:]:
        role = item.get("role")
        content = item.get("content", item.get("message"))

        if role in ("user", "assistant") and isinstance(content, str):
            messages.append({
                "role": role,
                "content": content
            })

    messages.append({
        "role": "user",
        "content": message
    })

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                OLLAMA_URL,
                json={
                      "model": MODEL_NAME,
    "messages": messages,
    "stream": False,
    "options": {
        "num_predict": 220,
        "temperature": 0.4,
        "repeat_penalty": 1.2
    }
                }
            )

            response.raise_for_status()
            data = response.json()

            reply = data.get("message", {}).get("content", "")
            return reply.strip() or "Şu anda yanıt oluşturamadım."

    except httpx.HTTPError:
        return (
            "Yapay zekâ servisine bağlanılamadı. "
            "Lütfen Ollama'nın çalıştığını kontrol edin."
        )
