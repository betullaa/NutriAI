
import re

from app.services.knowledge_service import load_nutrition_knowledge
from app.services.chat_safety import normalize_chat_text


def get_verified_answer(question: str) -> str | None:
    """
    NutriAI bilgi bankasının desteklediği belirli
    protein sorularına hazırlanmış cevaplar döndürür.

    Desteklenmeyen sorularda None döndürür.
    """

    question_lower = normalize_chat_text(question).rstrip("? .")

    # Şimdilik yalnızca protein sorularını ele al.
    if not re.fullmatch(
        r"(?:mercimekte|yumurtada) protein (?:var mi|bulunur mu)|"
        r"(?:mercimek|yumurta|mercimek ve yumurta|yumurta ve mercimek)"
        r" protein kaynagi (?:mi|midir)",
        question_lower,
    ):
        return None

    # Hangi besinlerin sorulduğunu belirle.
    asks_lentil = bool(
        re.search(r"\bmercimek\w*\b", question_lower)
    )
    asks_egg = bool(
        re.search(r"\byumurta\w*\b", question_lower)
    )

    if not asks_lentil and not asks_egg:
        return None

    # Bilgi bankasının ilgili bilgileri içerdiğini kontrol et.
    knowledge = load_nutrition_knowledge().casefold()

    if "mercimek" not in knowledge or "yumurta" not in knowledge:
        return None

    answers = []

    if asks_lentil:
        answers.append(
            "Mercimek: Bitkisel protein kaynağı olan "
            "bir kuru baklagildir."
        )

    if asks_egg:
        answers.append(
            "Yumurta: Hayvansal protein kaynağıdır."
        )

    answers.append(
        "Kaynak: NutriAI Temel Beslenme Bilgi Bankası, "
        "Bölüm 2 - Protein kaynakları; MedlinePlus — Protein in diet "
        "(https://medlineplus.gov/ency/article/002467.htm)."
    )

    return "\n\n".join(answers)
