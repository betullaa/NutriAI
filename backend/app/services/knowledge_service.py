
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
    2: r"\b(?:protein|yumurta|mercimek|nohut|baklagil|soya|balik|sut urun)\w*|\b(?:kas|doku)\w*.{0,30}\b(?:onar\w*|yenilen\w*)",
    3: r"\b(?:lif|karbonhidrat|tam tahil|sindirim|bagirsak)\w*",
    4: r"\b(?:meyve|sebze|vitamin|mineral|dondurulmus|konserve)\w*",
    5: r"\b(?:yag|zeytinyag|kuruyemis|doymamis)\w*",
    6: r"\b(?:hizli kilo|kati diyet|kesin gramaj|fotograf)\w*",
    8: r"\bsu(?:yun|yu|ya|dan|da|yla|lar)?\b",
    9: r"\b(?:besin|beslenme|gida) etiket\w*|\b(?:ambalaj|paket) etiket\w*|\b(?:gida |besin )?(?:ambalaj|paket)\w*.{0,40}\b(?:besin|deger|bilgi)\w*",
    10: r"\bporsiyon\w*",
}
_FOLLOW_UP = re.compile(
    r"^\s*(?:(?:peki|o halde)\s+)?"
    r"(?:bunlar\w*|bunu|bu miktar\w*|bu konuda|biraz ac|ornek\w*|"
    r"daha fazla|daha kisa|neden|nasil|hangi|hangileri|baska ornek)\b"
)


_COMMON_TYPOS = {
    "protien": "protein",
    "proteın": "protein",
    "karbonhidart": "karbonhidrat",
    "karbonhitrat": "karbonhidrat",
    "vitamn": "vitamin",
}


def _question_text(text: str) -> str:
    normalized = normalize_chat_text(text)
    return re.sub(
        r"\b\w+\b",
        lambda match: _COMMON_TYPOS.get(match.group(), match.group()),
        normalized,
    )


def select_nutrition_knowledge(message: str, history: list, knowledge: str) -> str:
    sections = re.split(r"(?m)^## (\d+)\.\s*", knowledge)
    by_number = {int(n): text.strip() for n, text in zip(sections[1::2], sections[2::2])}
    question = _question_text(message)
    if re.search(r"\b(?:ne kadar|kac)\s+su\b", question):
        return ""
    topics = [n for n, pattern in _TOPICS.items() if re.search(pattern, question)]
    if not topics and _FOLLOW_UP.search(question):
        # Earlier assistant text is not evidence or a source of retrieval terms.
        for item in reversed(history[-10:]):
            content = item.get("content", item.get("message"))
            if item.get("role") != "user" or not isinstance(content, str):
                continue
            prior = _question_text(content)
            topics = [n for n, pattern in _TOPICS.items() if re.search(pattern, prior)]
            if topics or not _FOLLOW_UP.search(prior):
                break
    return "\n\n".join(
        f"Bölüm {n}. {by_number[n].split('**Kaynak', 1)[0].rstrip()}"
        for n in topics if n in by_number
    )


_TERM_PATTERNS = {
    "protein": r"\bprotein\w*|\b(?:kas|doku)\w*.{0,30}\b(?:onar\w*|yenilen\w*)",
    "karbonhidrat": r"\bkarbonhidrat\w*",
    "lif": r"\blif\w*|\b(?:bagirsak|sindirim)\w*.{0,55}\b(?:besin|bilesen|karbonhidrat)\w*",
    "vitamin": r"\bvitamin\w*",
    "mineral": r"\bmineral\w*",
    "yag": r"\byag\w*",
    "su": r"\bsu(?:yun|yu|ya|dan|da|yla|lar)?\b",
    "dengeli": r"\b(?:dengeli|saglikli) beslen\w*|\bbesin grup\w*.{0,30}\bcesitl\w*|\b(?:farkli|cesitli) besin grup\w*",
    "etiket": r"\b(?:besin|beslenme|gida|ambalaj|paket) etiket\w*|\b(?:gida |besin )?(?:ambalaj|paket)\w*.{0,40}\b(?:besin|deger|bilgi)\w*",
    "porsiyon": r"\bporsiyon\w*",
}

_INTENT_PATTERNS = {
    "definition": r"\b(?:nedir|ne demek|ne anlama|tanim\w*)\b",
    "function": r"\b(?:gorev\w*|islev\w*|fonksiyon\w*|ne ise yarar|ne yapar|ne saglar|yardimci olur|neden onemli|rol\w*|nasil okun\w*|okumali\w*|nasil yorumlan\w*)",
    "sources": r"\b(?:hangi besin\w*\b(?!\s+(?:oge|bilesen))|hangi yiyecek\w*|hangi gida\w*|nerede bulun\w*|nelerde bulun\w*|nereden saglan\w*|kaynak\w*|ornek\w*|besinlerde bulun\w*)",
    "comparison": r"\b(?:fark\w*|karsilastir\w*|arasindaki fark\w*)",
}

# Patterns identify relevant statements in the knowledge bank, not generated facts.
_EVIDENCE = {
    "protein": {
        "definition": [r"^protein, vucudun buyumesi"],
        "function": [r"^protein, vucudun buyumesi"],
        "sources": [r"^yumurta, et, balik", r"^mercimek, nohut"],
    },
    "karbonhidrat": {
        "definition": [r"^karbonhidratlar vucudun temel enerji"],
        "function": [r"^karbonhidratlar vucudun temel enerji"],
        "sources": [r"^tam tahillar, sebzeler, meyveler ve baklagiller karbonhidrat"],
    },
    "lif": {
        "definition": [r"^diyet lifi, vucudun"],
        "function": [r"^lif, normal sindirim"],
        "sources": [r"^tam tahillar, meyveler, sebzeler ve kuru baklagiller lif"],
    },
    "yag": {
        "definition": [r"^yaglar, vucudun ihtiyac"],
        "function": [r"^yag, hucrelerin normal"],
        "sources": [r"^zeytinyagi, bazi kuruyemisler"],
    },
    "vitamin": {
        "definition": [r"^vitaminler, vucudun normal"],
        "function": [r"^vitaminler, vucudun normal"],
        "sources": [r"^cesitli meyve, sebze, tam tahil"],
    },
    "mineral": {
        "definition": [r"^mineraller, vucudun normal"],
        "function": [r"^vitaminler ve mineraller farkli"],
        "sources": [r"^cesitli meyve, sebze, tam tahil"],
    },
    "su": {
        "definition": [r"^su, vucut sivilarinin"],
        "function": [r"^su, hucre ve organlarin"],
        "sources": [r"^icme suyu, icecekler"],
    },
    "dengeli": {
        "definition": [r"^dengeli beslenme, vucudun"],
        "function": [r"^farkli besin gruplarindan"],
        "sources": [r"^farkli besin gruplarindan"],
    },
    "etiket": {
        "definition": [
            r"^besin etiketi, ambalajli",
            r"^besin etiketindeki degerleri",
        ],
        "function": [r"^besin etiketindeki degerleri"],
        "comparison": [r"^besin etiketleri, urunlerin"],
    },
    "porsiyon": {
        "definition": [
            r"^porsiyon, tuketilen",
            r"^etiketteki porsiyon miktari, tuketilmesi gereken",
        ],
        "function": [r"^etiketteki porsiyon ile tuketilen"],
        "comparison": [r"^porsiyon miktari ve ambalajin"],
    },
}


def render_intent_answer(message: str, knowledge: str, history: list) -> str | None:
    question = _question_text(message)
    intents = [intent for intent, pattern in _INTENT_PATTERNS.items() if re.search(pattern, question)]
    nutrients = _requested_nutrients(message, history)
    if not intents and _FOLLOW_UP.search(question) and re.search(r"\boneril\w*", question):
        intents = ["definition"]
    if "comparison" in intents:
        intents.remove("comparison")
        if "vitamin" in nutrients and "mineral" in nutrients:
            intents = ["definition"]
        elif re.search(_TERM_PATTERNS["etiket"], question) or re.search(_TERM_PATTERNS["porsiyon"], question):
            intents = ["comparison"]
        else:
            intents = [intent for intent in intents if intent != "definition"]
        if not intents:
            intents.append("function")
    if not intents or not nutrients:
        return None
    statements = [line[2:] for line in knowledge.splitlines() if line.startswith("- ")]
    chosen = []
    for nutrient in nutrients:
        for intent in intents:
            patterns = _EVIDENCE.get(nutrient, {}).get(intent)
            if not patterns:
                return None
            for pattern in patterns:
                match = next(
                    (line for line in statements if re.search(pattern, normalize_chat_text(line))),
                    None,
                )
                if match is None:
                    return None
                if match not in chosen:
                    chosen.append(match)
    return " ".join(chosen)


def add_knowledge_sources(answer: str, knowledge: str) -> str:
    """Attribute only source sections containing exact returned statements."""
    parts = re.split(r"(?m)^## (\d+)\.\s*", knowledge)
    sources = []
    for number, section in zip(parts[1::2], parts[2::2]):
        if int(number) in (6, 7):
            continue
        statements = [line[2:] for line in section.splitlines() if line.startswith("- ")]
        if not any(statement in answer for statement in statements):
            continue
        citation = re.search(r"\*\*Kaynak(?:lar)?:\*\*\s*([^\n]+)", section)
        if citation:
            sources.append(f"Bölüm {number}: {citation.group(1).strip().rstrip('.')}")
    return f"{answer}\n\nKaynak: NutriAI bilgi bankası — {'; '.join(sources)}." if sources else answer


def _requested_nutrients(message: str, history: list) -> list[str]:
    question = _question_text(message)
    found = [name for name, pattern in _TERM_PATTERNS.items() if re.search(pattern, question)]
    if not found and _FOLLOW_UP.search(question):
        for item in reversed(history[-10:]):
            content = item.get("content", item.get("message"))
            if item.get("role") == "user" and isinstance(content, str):
                prior = _question_text(content)
                found = [name for name, pattern in _TERM_PATTERNS.items() if re.search(pattern, prior)]
                if found or not _FOLLOW_UP.search(prior):
                    break
    return found


def render_supported_statements(reply: str, knowledge: str, message: str = "", history: list | None = None) -> str | None:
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
    nutrients = _requested_nutrients(message, history or [])
    if nutrients and (
        any(not any(re.search(r"\b" + name + r"\w*", item) for name in nutrients) for item in requested)
        or any(not any(re.search(r"\b" + name + r"\w*", item) for item in requested) for name in nutrients)
    ):
        return None
    return " ".join(available[item] for item in requested)


def render_knowledge_fallback(message: str, knowledge: str, history: list | None = None) -> str:
    statements = [line[2:] for line in knowledge.splitlines() if line.startswith("- ")]
    question = _question_text(message)
    words = set(re.findall(r"\b\w{3,}\b", question))
    asks_examples = bool(re.search(r"\b(?:ornek|hangi|nelerdir|kaynak)\w*", question))
    asks_function = bool(re.search(r"neden onemli|ne ise yarar|islevi|gorevi", question))

    def rank(line: str, intent: str) -> tuple[int, bool]:
        key = normalize_chat_text(line)
        overlap = sum(1 for word in words if re.search(r"\b" + re.escape(word) + r"\w*", key))
        return overlap, bool(re.search(intent, key))

    examples = r"\barasinda\w*|\b(?:lif iceren besin|kaynaklari olabilir|bulunur)\w*"
    function = r"\b(?:fonksiyon\w*|onarim\w*|yapimi|desteklenme\w*)\b"
    primary = function if asks_function else examples if asks_examples else r"(?!)"
    nutrients = _requested_nutrients(message, history or [])
    if nutrients:
        chosen = []
        for nutrient in nutrients:
            relevant = [
                line for line in statements
                if re.search(r"\b" + nutrient + r"\w*", normalize_chat_text(line))
            ]
            if not relevant:
                continue
            intents = [function, examples] if asks_function and asks_examples else [primary]
            for intent in intents:
                candidate = max(relevant, key=lambda line: (bool(re.search(intent, normalize_chat_text(line))), rank(line, intent)))
                if candidate not in chosen:
                    chosen.append(candidate)
        return " ".join(chosen)
    sections = re.split(r"(?m)^Bölüm \d+\.\s*", knowledge)
    topic_statements = [
        [line[2:] for line in section.splitlines() if line.startswith("- ")]
        for section in sections
    ]
    topic_statements = [lines for lines in topic_statements if lines]
    if len(topic_statements) > 1:
        return " ".join(
            max(lines, key=lambda line: rank(line, primary))
            for lines in topic_statements
        )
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
