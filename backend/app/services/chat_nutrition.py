"""Read-only catalogue answers for explicit nutrition and portion questions."""

import re
from dataclasses import dataclass

from app.services import nutrition
from app.services.chat_safety import normalize_chat_text


_AMOUNT = re.compile(
    r"(?<![\w.,])([+-]?\d+(?:[.,]\d+)?)(?![\d.,])\s*"
    r"(gram(?:lik|da)?|g|mililitre(?:lik|de)?|ml|litre(?:lik|de)?|lt|l|"
    r"kilogram(?:lik|da)?|kg)\b"
)
_REQUEST = re.compile(
    r"\b(?:besin deger\w*|besin bilgi\w*|kalorisi|makrolar\w*|besin hesabi|porsiyon hesabi|"
    r"(?:kac|ne kadar) (?:kcal|kalori|enerji|protein|karbonhidrat|yag|lif)|"
    r"(?:kalori|enerji|protein|karbonhidrat|yag|lif) (?:miktari|degeri|kac|ne kadar)|"
    r"how (?:many calories|much protein)|nutrition facts)\b"
)
_NUMBERED_PROFILE = re.compile(r"^(?:profil\s+(\d+)|(\d+)\.?\s*profil)(?:\s|$)")
_FOLLOW_UP = re.compile(
    r"^(?:(?:peki|ya|ve)\s+)?[+-]?\d+(?:[.,]\d+)?\s*"
    r"(?:g|gram|ml|mililitre|l|lt|litre|kg|kilogram)(?:\s+(?:icin|olursa))?[?.!]*$"
)
_UNSUPPORTED_PORTION = re.compile(r"\b(?:bardak|kase|tabak|fincan|dilim|adet|kasik|porsiyon)\b")
_COUNT_PORTION = re.compile(r"\b\d+(?:[.,]\d+)?\s+(?:bardak|kase|tabak|fincan|dilim|adet|kasik|porsiyon)\b")
_AMBIGUOUS_AMOUNT = re.compile(r"\d\s*(?:[-–—/]|ila\b|ile\b|veya\b|to\b)\s*\d")
_NUTRIENTS = (
    ("Enerji", "energy_kcal", "kcal"),
    ("Protein", "protein_g", "g"),
    ("Toplam karbonhidrat", "carbs_total_g", "g"),
    ("Yağ", "fat_g", "g"),
    ("Lif", "fiber_g", "g"),
)


@dataclass
class Selection:
    food: dict | None = None
    profile: dict | None = None
    grams: float | None = None
    portion_issue: str | None = None
    ambiguous_food: bool = False


def _key(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", normalize_chat_text(text)))


def _matches(text: str, aliases: list[tuple[str, str]]) -> set[str]:
    spans = [
        (m.start(), m.end(), identity)
        for phrase, identity in aliases
        for m in re.finditer(
            rf"(?<!\w){re.escape(phrase)}(?:nin|nun|nın|in|un|nda|nde|da|de)?(?!\w)",
            text,
        )
    ]
    return {
        identity
        for start, end, identity in spans
        if not any(
            left <= start and end <= right and (left < start or end < right)
            for left, right, _ in spans
        )
    }


def _lookup(foods: list[dict]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    dishes = []
    profiles = []
    for food in foods:
        dish_names = {_key(name) for name in (
            food["name_tr"], food["name_en"], *food["aliases"],
        )}
        dishes.extend((name, food["food_id"]) for name in dish_names)
        for profile in food["profiles"]:
            profiles.extend(
                (name, profile["profile_id"])
                for name in {_key(profile["name_tr"]), _key(profile["name_en"])} - dish_names
            )
    return dishes, profiles


def _update_portion(selection: Selection, text: str) -> None:
    amounts = _AMOUNT.findall(text)
    if not amounts and not _UNSUPPORTED_PORTION.search(text):
        return
    selection.grams = None
    if any(unit.startswith(("ml", "mililitre", "l")) for _, unit in amounts):
        selection.portion_issue = "Mililitre ve gram farklı birimlerdir. Porsiyonun ağırlığını gram olarak yazar mısınız?"
    elif (
        len(amounts) != 1
        or amounts[0][1].startswith("k")
        or _COUNT_PORTION.search(text)
        or _AMBIGUOUS_AMOUNT.search(text)
    ):
        selection.portion_issue = "Hesaplamak için tek bir porsiyon ağırlığını gram olarak yazın."
    else:
        grams = float(amounts[0][0].replace(",", "."))
        if 0.01 <= grams <= 10000:
            selection.grams = grams
            selection.portion_issue = None
        else:
            selection.portion_issue = "Porsiyon ağırlığını 0,01 ile 10.000 gram arasında yazın."


def _number(value: float) -> str:
    return format(value, ".8g").replace(".", ",")


def _render(result: dict) -> str:
    source = result["source"]
    lines = [f'{result["food_name_tr"]} · {result["profile_name_tr"]} · {_number(result["portion_g"])} g']
    for title, key, unit in _NUTRIENTS:
        value = result["nutrients"][key]
        lines.append(f"{title}: {_number(value) + ' ' + unit if value is not None else 'Veri yok'}")
    lines.extend([
        f'Kaynak: USDA {source["source_release"]}, FNDDS {source["source_record_id"]}.',
        source["source_url"],
        f'Katalog sürümü: {result["catalog_version"]}. {result["limitations"]}',
    ])
    return "\n".join(lines)


def get_catalog_answer(message: str, history: list) -> str | None:
    turns = [
        normalize_chat_text(content)
        for item in history[-10:]
        if item.get("role") == "user"
        and isinstance(content := item.get("content", item.get("message")), str)
    ] + [normalize_chat_text(message)]
    if not any(_REQUEST.search(turn) or _AMOUNT.search(turn) or _COUNT_PORTION.search(turn) for turn in turns):
        return None
    try:
        foods = nutrition.list_foods()
        dishes, profile_aliases = _lookup(foods)
        by_food = {food["food_id"]: food for food in foods}
        by_profile = {p["profile_id"]: (f, p) for f in foods for p in f["profiles"]}
        selection = None
        for turn in turns:
            lookup_text = _key(turn)
            dish_ids = _matches(lookup_text, dishes)
            profile_ids = _matches(lookup_text, profile_aliases)
            dish_ids.update(by_profile[p][0]["food_id"] for p in profile_ids)
            option = _NUMBERED_PROFILE.match(turn)
            explicit_request = bool(_REQUEST.search(turn) or _AMOUNT.search(turn) or _COUNT_PORTION.search(turn))
            follow_up = bool(option or _FOLLOW_UP.match(turn) or (
                dish_ids and any(
                    phrase == lookup_text
                    for phrase, _ in dishes + profile_aliases
                )
            ))
            if not explicit_request and not (selection is not None and follow_up):
                selection = None
                continue
            selection = selection or Selection()
            if len(dish_ids) > 1:
                selection = Selection(ambiguous_food=True)
                continue
            if len(dish_ids) == 1:
                food = by_food[next(iter(dish_ids))]
                if selection.food is not None and food != selection.food:
                    selection = Selection()
                selection.food = food
                selection.ambiguous_food = False
            elif explicit_request and not follow_up:
                selection = Selection()
            if selection.food is not None:
                profiles = selection.food["profiles"]
                if option:
                    index = int(option[1] or option[2])
                    selection.profile = profiles[index - 1] if 1 <= index <= len(profiles) else None
                elif profile_ids:
                    selection.profile = by_profile[next(iter(profile_ids))][1] if len(profile_ids) == 1 else None
            _update_portion(selection, turn)

        if selection is None:
            return None
        if selection.food is None:
            return (
                "Birden fazla yemek adı buldum. Hangisi için hesaplayayım?"
                if selection.ambiguous_food
                else "Katalogda tek bir yemek veya içecek eşleştiremedim. Türkçe ya da İngilizce adını yazar mısınız?"
            )
        food = selection.food
        if not food["profiles"]:
            return f'{food["name_tr"]} için katalogda doğrulanmış besin profili bulunmuyor.'
        if selection.profile is None:
            options = "\n".join(f"{i}. {p['name_tr']}" for i, p in enumerate(food["profiles"], 1))
            return f'{food["name_tr"]} için hazırlanışınıza uygun profili seçin. Örneğin “profil 1” yazın.\n{options}'
        if selection.portion_issue:
            return selection.portion_issue
        if selection.grams is None:
            return "Porsiyonun ağırlığını gram olarak yazar mısınız? Örneğin 150 g."
        return _render(nutrition.calculate_nutrition(selection.profile["profile_id"], selection.grams))
    except nutrition.NutritionCatalogError:
        return "Besin kataloğuna şu anda erişemiyorum. Lütfen daha sonra tekrar deneyin."
