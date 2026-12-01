"""
Yemek Tanıma Servisi — Yerel Ollama Entegrasyonu

Yerel qwen2.5vl:7b modeline işlenmiş JPEG fotoğrafını gönderir.
Modelin yemek algılama kararını ve Türkçe yemek adı tahminini işler.
Yalnızca yerel Ollama API'si ile iletişim kurar.

Yanıt biçiminin geçerli olması, modelin tahmininin doğru olduğunu
garanti etmez.
"""

import base64
import json
import logging
from typing import Literal

import httpx

logger = logging.getLogger(__name__)

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "qwen2.5vl:7b"
REQUEST_TIMEOUT = 60.0

PROMPT = (
    "Görselde insan tüketimi için sunulmuş bir yiyecek veya içecek "
    "olup olmadığını değerlendir. "
    "Canlı hayvanları, eşyaları ve yiyecek resimleri içeren nesneleri "
    "yemek olarak kabul etme. "
    "Yalnızca şu iki alanı içeren bir JSON nesnesi döndür: "
    "is_food ve food_name. "
    "Yiyecek veya içecek varsa is_food true olsun; "
    "food_name alanına Türkçe adını yaz. "
    "Görünmeyen malzemeleri veya yemeğin türünü uydurma. "
    "Yiyecek veya içecek yoksa is_food false, "
    "food_name boş metin olsun. "
    "Yemek olup olmadığından emin değilsen is_food null, "
    "food_name boş metin olsun. "
    "JSON dışında açıklama yazma."
)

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

FallbackStatus = Literal["not_food", "uncertain", "error"]


async def recognize_food(
    image_data: bytes,
    client: httpx.AsyncClient | None = None,
) -> dict:
    """
    İşlenmiş JPEG görselini yerel Ollama modeliyle değerlendirir.

    Durumlar:
        predicted: Yemek adı tahmini üretildi; doğruluğu garanti değildir.
        not_food: Model yiyecek veya içecek algılamadığını bildirdi.
        uncertain: Model tanıma konusunda belirsizlik bildirdi.
        error: İletişim, servis veya yanıt biçimi hatası oluştu.

    confidence alanındaki 0.0, mevcut API ile uyumluluk için kullanılan
    sabit değerdir; ölçülmüş bir güven veya doğruluk puanı değildir.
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
                "num_predict": 128,
            },
        }

        if client is not None:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
        else:
            async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as default_client:
                response = await default_client.post(OLLAMA_URL, json=payload)
                response.raise_for_status()

        try:
            result = response.json()
        except ValueError:
            return _fallback("Ollama servisi geçerli JSON döndürmedi.")

        if not isinstance(result, dict):
            return _fallback("Ollama servis yanıtının biçimi geçersiz.")

        raw_text = result.get("response")

        if not isinstance(raw_text, str):
            return _fallback("Ollama yanıtında geçerli metin alanı yok.")

        raw_text = raw_text.strip()

        if not raw_text:
            logger.warning("Ollama boş yanıt döndürdü.")
            return _fallback("Model boş yanıt döndürdü.")

        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            logger.warning("Model yanıtı geçerli JSON değil.")
            return _fallback("Model geçerli JSON yanıtı döndürmedi.")

        if (
            not isinstance(data, dict)
            or "is_food" not in data
            or "food_name" not in data
        ):
            return _fallback("Model yanıtında gerekli alanlar eksik.")

        is_food = data["is_food"]
        name = data["food_name"]

        if not isinstance(name, str):
            return _fallback("Model yanıtındaki yemek adı geçersiz.")

        name = name.strip()

        if is_food is False:
            if name:
                return _fallback("Model yanıtında çelişkili alanlar var.")

            return _fallback(
                "Model bu görselde yiyecek veya içecek algılamadı.",
                status="not_food",
            )

        if is_food is None:
            if name:
                return _fallback("Model yanıtında çelişkili alanlar var.")

            return _fallback(
                "Görselin yiyecek veya içecek içerdiği belirlenemedi.",
                status="uncertain",
            )

        # Yalnızca gerçek JSON boolean true kabul edilir.
        # Örneğin "true" metni veya 1 sayısı kabul edilmez.
        if is_food is not True:
            return _fallback("Model yanıtındaki is_food alanı geçersiz.")

        if len(name) > MAX_FOOD_NAME_LENGTH:
            return _fallback("Modelin döndürdüğü yemek adı çok uzun.")

        if name.lower() in _INVALID_NAMES:
            return _fallback(
                "Model yiyecek algıladı ancak adını belirleyemedi.",
                status="uncertain",
            )

        return {
            "status": "predicted",
            "food_name": name,
            "confidence": 0.0,
            "is_placeholder": False,
            "message": (
                "Yemek adı yerel Ollama modeli tarafından tahmin edilmiştir. "
                "Bu tahmin doğrulanmış bir sonuç değildir. "
                "Bu model için ölçülmüş bir güven puanı sunulmamaktadır."
            ),
        }

    except httpx.ConnectError:
        logger.error("Ollama'ya bağlanılamadı.")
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
        status_code = exc.response.status_code
        logger.error("Ollama HTTP hatası: %d", status_code)

        if status_code == 404:
            return _fallback(
                "Ollama model veya API adresi bulunamadı. "
                f"'{OLLAMA_MODEL}' modelinin kurulu olduğunu "
                "ve Ollama adresini kontrol edin."
            )

        return _fallback(f"Ollama HTTP hatası: {status_code}")

    except Exception:
        logger.exception("Yemek tanıma sırasında beklenmeyen hata.")
        return _fallback(
            "Yemek tanıma sırasında beklenmeyen bir hata oluştu."
        )


def _fallback(
    message: str,
    status: FallbackStatus = "error",
) -> dict:
    """
    Tanıma yapılamadığında veya servis hatasında standart yanıt döndürür.

    is_placeholder alanı mevcut istemciyle uyumluluk için korunur.
    Sonucun neden kullanılamadığı status alanıyla belirtilir.
    """
    return {
        "status": status,
        "food_name": "Tanımlanamadı",
        "confidence": 0.0,
        "is_placeholder": True,
        "message": message,
    }