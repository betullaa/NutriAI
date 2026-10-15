"""
Yemek Tanıma Servisi — Yerel Ollama Entegrasyonu

Bilgisayarda çalışan Ollama'nın qwen2.5vl:3b görsel modeline
işlenmiş JPEG fotoğrafını göndererek yemeğin adını Türkçe tahmin eder.
Hiçbir bulut servisine veri göndermez; yalnızca yerel API ile iletişim kurar.
"""

import base64
import json
import logging

import httpx

logger = logging.getLogger(__name__)

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "qwen2.5vl:7b"
REQUEST_TIMEOUT = 60.0  # saniye

PROMPT = (
    "Fotoğrafa dikkatlice bak. "
    "Yemeğin biçimini, görünen malzemelerini, pişirme yöntemini ve sunum şeklini incele. "
    "Bu görsel ipuçlarına dayanarak fotoğraftaki ana yemeğin Türkçe adını tahmin et. "
    "Yalnızca genel bir kategori adı vermek yerine, "
    "görsel kanıtlar yeterliyse yemeğin daha özgül ve bilinen adını tercih et. "
    "Ancak emin değilsen özgül bir ad uydurmak yerine genel adı kullanabilirsin. "
    "Fotoğrafta yemek yoksa veya ne olduğunu belirleyemiyorsan food_name değerini boş bırak. "
    "Yanıtını yalnızca JSON formatında ver. "
    "JSON içinde tek bir alan olacak: food_name. "
    "Sadece JSON yaz, başka hiçbir metin ekleme. Yanıtı tekrar etme."
)

# Model şablon/geçersiz değer döndürürse başarılı tanıma olarak kabul etme.
_INVALID_NAMES = frozenset({
    "yemek adı",
    "yemek adi",
    "tanımlanamadı",
    "tanimlanamadi",
    "bilinmiyor",
    "belirsiz",
    "yok",
    "boş",
    "bos",
    "null",
    "none",
    "unknown",
    "n/a",
    "",
})

MAX_FOOD_NAME_LENGTH = 100


async def recognize_food(image_data: bytes) -> dict:
    """
    Yemek fotoğrafını analiz eder ve yemeği tanımlar.

    Args:
        image_data: İşlenmiş JPEG formatında görsel verisi

    Returns:
        Tanıma sonucu dict'i:
            - food_name (str): Tahmin edilen yemek adı
            - confidence (float): Güven puanı (model kalibre edilmediği için 0.0)
            - is_placeholder (bool): Gerçek model yanıtı mı yoksa fallback mi
            - message (str): Kullanıcıya bilgi mesajı
    """
    try:
        image_b64 = base64.b64encode(image_data).decode("utf-8")

        payload = {
            "model": OLLAMA_MODEL,
            "prompt": PROMPT,
            "images": [image_b64],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.2,
                "num_predict": 64,
            },
        }

        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()

        result = response.json()
        raw_text = result.get("response", "").strip()

        if not raw_text:
            logger.warning("Ollama boş yanıt döndürdü.")
            return _fallback("Model boş yanıt döndürdü.")

        food_name = _parse_food_name(raw_text)

        if not food_name:
            logger.warning("Ollama yanıtı ayrıştırılamadı: %s", raw_text[:200])
            return _fallback("Model yanıtı ayrıştırılamadı.")

        if food_name.lower().strip() in _INVALID_NAMES:
            logger.info("Model geçersiz/şablon değer döndürdü: %s", food_name)
            return _fallback(
                "Model, fotoğraftaki yemeği güvenilir biçimde tanıyamadı. "
                "Lütfen daha net bir fotoğraf çekmeyi deneyin."
            )

        return {
            "food_name": food_name,
            "confidence": 0.0,
            "is_placeholder": False,
            "message": (
                "Yemek adı yerel AI modeli (Ollama) tarafından tahmin edilmiştir. "
                "Model güven puanı kalibre edilmediğinden kesin tanı olarak değerlendirilmemelidir."
            ),
        }

    except httpx.ConnectError:
        logger.error("Ollama'ya bağlanılamadı. Servis çalışıyor mu?")
        return _fallback(
            "Ollama servisine bağlanılamadı. "
            "Lütfen Ollama'nın çalıştığından emin olun."
        )

    except httpx.TimeoutException:
        logger.error("Ollama isteği zaman aşımına uğradı.")
        return _fallback(
            "Yemek tanıma isteği zaman aşımına uğradı. "
            "Lütfen daha sonra tekrar deneyin."
        )

    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        logger.error("Ollama HTTP hatası: %d", status)
        if status == 404:
            return _fallback(
                f"'{OLLAMA_MODEL}' modeli Ollama'da bulunamadı. "
                f"Lütfen 'ollama pull {OLLAMA_MODEL}' komutuyla modeli indirin."
            )
        return _fallback(f"Ollama HTTP hatası: {status}")

    except Exception:
        logger.exception("Yemek tanıma sırasında beklenmeyen hata.")
        return _fallback("Yemek tanıma sırasında beklenmeyen bir hata oluştu.")


def _parse_food_name(raw_text: str) -> str | None:
    """
    Modelin ham metin yanıtından food_name değerini güvenli şekilde çıkarır.

    Geçerli bir isim bulunamazsa None döner.
    """
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    name = data.get("food_name")

    if not isinstance(name, str):
        return None

    name = name.strip()

    if not name or len(name) > MAX_FOOD_NAME_LENGTH:
        return None

    return name


def _fallback(message: str) -> dict:
    """Hata / fallback durumunda döndürülecek standart placeholder yanıt."""
    return {
        "food_name": "Tanımlanamadı",
        "confidence": 0.0,
        "is_placeholder": True,
        "message": message,
    }
