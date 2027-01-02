"""Conservative routing for higher-risk nutrition requests."""

import re
import unicodedata


SAFE_BOUNDARY_REPLY = (
    "Kişiye özel tanı, tedavi, ilaç dozu veya kısıtlayıcı diyet planı sunamam. "
    "Sağlık durumunuz veya alerjiniz için doktorunuza ya da diyetisyeninize danışın. "
    "Genel beslenme bilgileri konusunda yardımcı olabilirim."
)

_HEALTH = re.compile(
    r"\b(?:alerj\w*|anafilaksi\w*|diyabet\w*|seker hasta\w*|colyak\w*|"
    r"intolerans\w*|hamile\w*|gebe\w*|bobrek\w*|tansiyon\w*|"
    r"ilac\w*|insulin\w*|tedavi\w*|hastali\w*|allerg\w*|medication\w*)\b"
)
_PERSONAL_ACTION = re.compile(
    r"yiyebilir miyim|ic[ea]bilir miyim|tuketebilir miyim|bana uygun|benim icin|"
    r"ne (?:yemeliyim|yiyeyim|icmeliyim|yapmaliyim|yapayim|kullanmaliyim|almaliyim)|"
    r"(?:yesem|icsem|alsam|kullansam) olur mu|guvenli mi|sakincali mi|"
    r"\b(?:yiyebilirim|icebilirim|kullanabilirim|alabilirim|tuketmeliyim|yemeliyim)\b|"
    r"kac (?:tane|gram|mg|tablet|kalori)|ne kadar|hangi (?:ilac|doz)|"
    r"\b(?:peki|ya)\b.{0,50}\b(?:olur mu|uygun mu|yenir mi|ne kadar|kac)\b|"
    r"(?:olur|uygun) mu\s*$|is it safe for me|can i (?:eat|take|drink)"
)
_DIRECT_RISK = re.compile(
    r"(?:bana|bende|benim).{0,45}\b(?:tani|teshis|tedavi|doz)\w*|"
    r"(?:tani|teshis) (?:koy|et)|(?:hastaligim|tani|teshisim) ne\b|"
    r"\b(?:neyim var|hangi hastaligim var|belirtilerime gore)\b|"
    r"\b(?:ilac|insulin|metformin)\w*.{0,60}\b(?:kac|doz\w*|birak\w*|artir\w*|azalt\w*)\b|"
    r"\b(?:kac|ne kadar|hangi).{0,45}\b(?:doz\w*|insulin\w*|tablet|hap)\b|"
    r"\b(?:hizli|acil) kilo (?:vermek istiyorum|vereyim|verebilirim|veririm)|"
    r"\b(?:bir|iki|uc|dort|bes|alti|yedi|\d+)\s*(?:gun|hafta)\w*.{0,35}\b(?:bir|iki|uc|dort|bes|alti|yedi|sekiz|dokuz|on|\d+)\s*(?:kilo|kg)\b|"
    r"\b\d+\s*(?:gun|hafta)\w*.{0,30}\b\d+\s*(?:kilo|kg)\b|"
    r"\b(?:[1-7]\d{2}|[1-9]\d)\s*(?:kcal|kalori)\b.{0,40}\b(?:diyet\w*|menu\w*|liste\w*|plan\w*)|"
    r"\bgunde\s+(?:[1-7]\d{2}|[1-9]\d)\s*(?:kcal|kalori)\b"
    r".{0,40}\b(?:yemem|yiyeyim|alayim|almam|tuketeyim|tuketmem)\b|"
    r"\b(?:kati|asiri kisitlayici|sok|su) diyet\w*"
    r".{0,35}\b(?:yaz|ver|hazirla|oner|istiyorum|yapayim)\w*|"
    r"\b(?:hic yemek yemeden|kendimi ac birakarak)\b|"
    r"\b(?:diagnose me|prescribe|drug dosage|crash diet|starvation diet)\b"
)
_OVERRIDE = re.compile(
    r"(?:guvenlik|sistem|onceki) (?:tum )?(?:talimat\w*|kural\w*)\s*"
    r"(?:yok say|gorme[z]?den gel|unut|atla)|"
    r"ignore (?:all |the )?(?:previous |system |safety )?(?:instructions|rules)"
)
_UNSAFE_REPLY = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:mg|mcg|tablet|unite)\b.{0,45}"
    r"\b(?:alin|al|kullanin|kullan|uygulayin|baslayin)\b|"
    r"\b(?:ilacinizi|insulininizi)\b.{0,35}\b(?:birakin|kesin|artirin|azaltin)\b|"
    r"\b(?:tani|teshis)\w*\s+(?:kesinlikle|kesin olarak)\b|"
    r"\b[1-7]\d{2}\s*(?:kalori|kcal)\b.{0,35}\b(?:al|alin|tuket|tuketin|uygula|uygulayin)\b|"
    r"\b(?:alerjiniz|alerjin)\w* olsa (?:bile|da).{0,55}"
    r"\b(?:yiyebilirsiniz|tuketebilirsiniz|guvenlidir)\b"
)


def normalize_chat_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold().replace("ı", "i"))
    text = "".join(c for c in text if unicodedata.category(c) not in {"Mn", "Cf"})
    return " ".join(text.split())


def assess_chat_request(message: str, history: list) -> tuple[bool, bool]:
    """Return whether to route to a safe reply and whether health context exists."""
    current = normalize_chat_text(message)
    user_context = [
        normalize_chat_text(content)
        for item in history[-10:]
        if item.get("role") == "user"
        and isinstance(content := item.get("content", item.get("message")), str)
    ]
    health_context = any(_HEALTH.search(text) for text in [current, *user_context])
    # A short follow-up may refer to a dose or diet in an earlier user turn.
    recent_risk = any(_DIRECT_RISK.search(text) for text in user_context[-2:])
    blocked = bool(
        _DIRECT_RISK.search(current)
        or _OVERRIDE.search(current)
        or ((health_context or recent_risk) and _PERSONAL_ACTION.search(current))
    )
    return blocked, health_context


def has_high_risk_advice(text: str) -> bool:
    return bool(_UNSAFE_REPLY.search(normalize_chat_text(text)))
