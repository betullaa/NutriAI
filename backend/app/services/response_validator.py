
import re

from app.services.chat_safety import normalize_chat_text


# Yanlışlıkla Türkçe cevaplara karışabilen
# Çince, Japonca ve Korece karakterleri tespit eder.
UNEXPECTED_CHARACTERS = re.compile(
    r"[\u3400-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0370-\u052F\u0590-\u08FF]"
)
_FOREIGN_PHRASE = re.compile(
    r"\b(?:you should|you can|it is|it helps|is important|are important|"
    r"in addition|for example|according to|here are|which helps|"
    r"good source of|make sure|however|the body|fiber supports|"
    r"protein helps|supports digestion|a healthy diet|"
    r"ist wichtig|zum beispiel|par exemple|vous pouvez|por ejemplo)\b",
    re.I,
)
_CITATION = re.compile(
    r"https?://|\bwww\.|\bdoi\b|\[(?:\d+|kaynak[^\]]*)\]|"
    r"\bkaynak(?:lar)?\s*:|\b(?:dso|who|usda|pubmed|harvard|tuber|nih|"
    r"saglik bakanligi|dunya saglik orgutu|bir arastirmaya gore|"
    r"calismaya gore|arastirmalar gosteriyor)\b"
)
_NUMBER_WORD_UNIT = re.compile(
    r"\b(?:bir|iki|uc|dort|bes|alti|yedi|sekiz|dokuz|on|yirmi|otuz|kirk|elli|"
    r"altmis|yetmis|seksen|doksan|yuz|bin|yarim|yuzde)\s+"
    r"(?:gram\w*|kg|mg|kcal|kalori\w*|litre\w*|mililitre\w*|"
    r"bardak\w*|porsiyon\w*|yuzde)\b|\byuzde\s+\w+"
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

    if has_unexpected_characters(text) or _FOREIGN_PHRASE.search(text):
        return False

    return True


def has_unsupported_details(text: str) -> bool:
    """General sections carry no quantitative nutrition values or model citations."""
    without_list_numbers = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)
    normalized = normalize_chat_text(without_list_numbers)
    return bool(
        re.search(r"\d|%", normalized)
        or _NUMBER_WORD_UNIT.search(normalized)
        or _CITATION.search(normalized)
    )
