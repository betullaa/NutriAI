
from pathlib import Path


KNOWLEDGE_FILE = (
    Path(__file__).resolve().parents[1]
    / "knowledge"
    / "nutrition_basics.md"
)


def load_nutrition_knowledge() -> str:
    """
    NutriAI'nin temel beslenme bilgi dosyasını okur.
    """
    if not KNOWLEDGE_FILE.is_file():
        raise FileNotFoundError(
            f"Beslenme bilgi dosyası bulunamadı: {KNOWLEDGE_FILE}"
        )

    return KNOWLEDGE_FILE.read_text(encoding="utf-8")
