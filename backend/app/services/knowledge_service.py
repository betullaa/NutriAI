
from pathlib import Path
import re

from app.services.chat_safety import normalize_chat_text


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


_TOPICS = {
    1: r"\b(?:dengeli|cesitlilik|olcululuk|yeterlilik|ogun|kahvalti|besin grup|"
       r"genel bilgi|saglikli beslen)\w*",
    2: r"\b(?:protein|yumurta|mercimek|nohut|baklagil|soya|balik|sut urun)\w*",
    3: r"\b(?:lif|karbonhidrat|tam tahil|sindirim)\w*",
    4: r"\b(?:meyve|sebze|vitamin|mineral|dondurulmus|konserve)\w*",
    5: r"\b(?:yag|zeytinyag|kuruyemis|doymamis)\w*",
    6: r"\b(?:hizli kilo|kati diyet|kesin gramaj|fotograf)\w*",
}
_FOLLOW_UP = re.compile(
    r"^\s*(?:(?:peki|o halde)\s+)?"
    r"(?:bunlar\w*|bunu|bu konuda|biraz ac|ornek\w*|"
    r"daha fazla|daha kisa|neden|hangileri|baska ornek)\b"
)


def select_nutrition_knowledge(message: str, history: list, knowledge: str) -> str:
    sections = re.split(r"(?m)^## (\d+)\.\s*", knowledge)
    by_number = {int(n): text.strip() for n, text in zip(sections[1::2], sections[2::2])}
    question = normalize_chat_text(message)
    topics = [n for n, pattern in _TOPICS.items() if re.search(pattern, question)]
    if not topics and _FOLLOW_UP.search(question):
        # Earlier assistant text is not evidence or a source of retrieval terms.
        for item in reversed(history[-10:]):
            content = item.get("content", item.get("message"))
            if item.get("role") != "user" or not isinstance(content, str):
                continue
            prior = normalize_chat_text(content)
            topics = [n for n, pattern in _TOPICS.items() if re.search(pattern, prior)]
            if topics or not _FOLLOW_UP.search(prior):
                break
    return "\n\n".join(
        f"Bölüm {n}. {by_number[n].split('**Kaynak', 1)[0].rstrip()}"
        for n in topics if n in by_number
    )


def render_supported_statements(reply: str, knowledge: str) -> str | None:
    """Return only canonical statements from the selected evidence."""
    def key(text: str) -> str:
        return normalize_chat_text(text).rstrip(".!?")

    available = {
        key(sentence): sentence
        for line in knowledge.splitlines() if line.startswith("- ")
        for sentence in re.split(r"(?<=[.!?])\s+", line[2:])
    }
    unnumbered = re.sub(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", "", reply.strip())
    requested = list(dict.fromkeys(
        key(part) for part in re.split(r"(?<=[.!?])\s+|\n+", unnumbered) if key(part)
    ))
    if not requested or any(item not in available for item in requested):
        return None
    return " ".join(available[item] for item in requested)


def render_knowledge_fallback(message: str, knowledge: str) -> str:
    statements = [line[2:] for line in knowledge.splitlines() if line.startswith("- ")]
    question = normalize_chat_text(message)
    words = set(re.findall(r"\b\w{3,}\b", question))
    asks_examples = bool(re.search(r"\b(?:ornek|hangi|nelerdir|kaynak)\w*", question))
    asks_function = bool(re.search(r"neden onemli|ne ise yarar|islevi|gorevi", question))

    def rank(line: str, intent: str) -> tuple[bool, int]:
        key = normalize_chat_text(line)
        return bool(re.search(intent, key)), len(words.intersection(key.split()))

    examples = r"\barasinda\w*|\b(?:lif iceren besin|kaynaklari olabilir|bulunur)\w*"
    function = r"\b(?:fonksiyon\w*|onarim\w*|yapimi|desteklenme\w*)\b"
    primary = function if asks_function else examples if asks_examples else r"(?!)"
    ranked = sorted(statements, key=lambda line: rank(line, primary), reverse=True)
    if ranked and asks_function and asks_examples:
        alternate = next(
            (line for line in sorted(statements, key=lambda line: rank(line, examples), reverse=True)
             if line != ranked[0] and rank(line, examples)[0]),
            None,
        )
        if alternate:
            return f"{ranked[0]} {alternate}"
    return " ".join(ranked[:2])
