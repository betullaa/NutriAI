
import re


# Yanlışlıkla Türkçe cevaplara karışabilen
# Çince, Japonca ve Korece karakterleri tespit eder.
UNEXPECTED_CHARACTERS = re.compile(
    r"[\u3400-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]"
)


def has_unexpected_characters(text: str) -> bool:
    """
    AI yanıtında beklenmeyen karakterler
    bulunup bulunmadığını kontrol eder.
    """
    return bool(UNEXPECTED_CHARACTERS.search(text))


def validate_chat_response(text: str) -> bool:
    """
    Yanıt boşsa veya beklenmeyen karakterler
    içeriyorsa geçersiz kabul eder.
    """
    if not text or not text.strip():
        return False

    if has_unexpected_characters(text):
        return False

    return True
