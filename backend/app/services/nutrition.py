"""Yerel besin kataloğu ve açık profil seçimine dayalı porsiyon hesabı."""

from copy import deepcopy
from functools import lru_cache
import json
from math import isfinite
from pathlib import Path
import re
from urllib.parse import urlsplit


CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "foods.v1.json"
NUTRIENT_UNITS = {
    "energy_kcal": "kcal",
    "protein_g": "g",
    "carbs_total_g": "g",
    "carbs_available_g": "g",
    "fat_g": "g",
    "fiber_g": "g",
}


class NutritionCatalogError(ValueError):
    """Katalog dosyası okunamadı veya geçersiz."""


class FoodNotFoundError(LookupError):
    """Yemek kimliği katalogda yok."""


class ProfileNotFoundError(LookupError):
    """Profil kimliği katalogda yok."""


class InvalidPortionError(ValueError):
    """Gramaj geçersiz veya sonuç sayısal aralık dışında."""


def get_nutrition_info(food_name: str) -> dict:
    """Fotoğraf analizi için mevcut, onaylanmamış besin yanıtını döndür."""
    return {
        "calories": None,
        "protein": None,
        "carbs": None,
        "fat": None,
        "fiber": None,
    }


def _require(condition, message):
    if not condition:
        raise NutritionCatalogError(message)


def _object_with_text(value, fields, context):
    _require(isinstance(value, dict), f"{context} nesne olmalı.")
    for field in fields:
        text = value.get(field)
        _require(isinstance(text, str) and bool(text.strip()),
                 f"{context}: {field} dolu bir metin olmalı.")


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _unique_json_object(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "JSON nesnesinde tekrarlanan alan var.")
    return result


def _reject_json_constant(value):
    raise NutritionCatalogError(f"Geçersiz JSON sayısı: {value}.")


def _valid_id(value):
    return re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", value) is not None


def _validate_profile(profile, sources, food_id):
    _object_with_text(
        profile,
        ("profile_id", "name_tr", "name_en", "preparation", "limitations"),
        f"{food_id} profili",
    )
    profile_id = profile["profile_id"]
    _require(_valid_id(profile_id), f"Geçersiz profil kimliği: {profile_id}.")
    _require(
        profile.get("basis_g") == 100
        and profile.get("edible_basis") == "ready_to_eat_edible_portion",
        f"{profile_id}: referans 100 g tüketime hazır yenilebilir ürün olmalı.",
    )
    _require(
        profile.get("source_verification") == "verified"
        and profile.get("match_scope") in ("general_reference", "specific_variant")
        and profile.get("requires_user_confirmation") is True,
        f"{profile_id}: doğrulama, tarif kapsamı veya kullanıcı onayı geçersiz.",
    )

    nutrients = profile.get("nutrients")
    _require(isinstance(nutrients, dict) and nutrients.keys() == NUTRIENT_UNITS.keys(),
             f"{profile_id}: besin alanları eksik veya geçersiz.")
    for key, value in nutrients.items():
        if key == "carbs_available_g" and value is None:
            continue
        _require(_finite_number(value) and value >= 0,
                 f"{profile_id}: {key} sonlu ve negatif olmayan bir sayı olmalı.")

    source = profile.get("source")
    _object_with_text(
        source,
        ("source_id", "source_record_id", "original_food_description", "source_url", "source_file"),
        f"{profile_id} kaynağı",
    )
    try:
        url = urlsplit(source["source_url"])
        valid_url = url.scheme == "https" and bool(url.hostname)
    except ValueError:
        valid_url = False
    _require(source["source_id"] in sources and valid_url,
             f"{profile_id}: kaynak bağlantısı veya kaynak kimliği geçersiz.")
    code = source.get("fndds_food_code")
    if source["source_id"].startswith("usda_fndds_") or code is not None:
        _require(isinstance(code, str) and re.fullmatch(r"[0-9]{8}", code)
                 and code == source["source_record_id"],
                 f"{profile_id}: FNDDS gıda kodu geçersiz.")
    fdc_id = source.get("fdc_id")
    _require("fdc_id" in source and (fdc_id is None or (type(fdc_id) is int and fdc_id > 0)),
             f"{profile_id}: FDC kimliği geçersiz.")


@lru_cache(maxsize=1)
def _read_catalog(path):
    try:
        catalog = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise NutritionCatalogError(f"Besin kataloğu okunamadı ({path.name}): {exc}") from exc

    _object_with_text(catalog, ("schema_version", "catalog_version"), "Besin kataloğu")
    _require(catalog["schema_version"] == "1.0.0", "Desteklenmeyen katalog şeması.")
    _require(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", catalog["catalog_version"]),
             "Geçersiz katalog sürümü.")
    _require(catalog.get("reference_basis_g") == 100, "Katalog referansı 100 g olmalı.")

    definitions = catalog.get("nutrient_definitions")
    _require(isinstance(definitions, dict) and definitions.keys() == NUTRIENT_UNITS.keys(),
             "Besin tanımları eksik veya geçersiz.")
    for key, unit in NUTRIENT_UNITS.items():
        definition = definitions[key]
        _object_with_text(definition, ("name_tr",), key)
        _require(definition.get("unit") == unit, f"{key}: geçersiz birim.")

    sources = catalog.get("sources")
    _require(isinstance(sources, dict) and sources, "Katalog kaynakları eksik.")
    for source_id, source in sources.items():
        _require(_valid_id(source_id), f"Geçersiz kaynak kimliği: {source_id}.")
        _object_with_text(source, ("source_release", "license", "attribution", "method"), source_id)

    foods = catalog.get("foods")
    _require(isinstance(foods, list) and foods, "Katalog yemek listesi eksik.")
    food_index = {}
    profile_index = {}
    model_classes = set()
    for food in foods:
        _object_with_text(food, ("food_id", "name_tr", "name_en"), "Yemek")
        _require("model_class" in food, "Model sınıfı alanı eksik.")
        food_id = food["food_id"]
        model_class = food["model_class"]
        _require(_valid_id(food_id) and food_id not in food_index,
                 f"Geçersiz veya tekrarlanan yemek kimliği: {food_id}.")
        if model_class is not None:
            _require(isinstance(model_class, str) and _valid_id(model_class)
                     and model_class not in model_classes,
                     f"Geçersiz veya tekrarlanan model sınıfı: {model_class}.")
            model_classes.add(model_class)
        aliases = food.get("aliases")
        _require(isinstance(aliases, list) and all(isinstance(alias, str) and alias.strip()
                                                   for alias in aliases),
                 f"{food_id}: alternatif adlar geçersiz.")
        profiles = food.get("profiles")
        _require(isinstance(profiles, list) and food.get("nutrition_available") is bool(profiles),
                 f"{food_id}: profil listesi ile besin bulunabilirliği uyuşmuyor.")
        food_index[food_id] = food
        for profile in profiles:
            _validate_profile(profile, sources, food_id)
            profile_id = profile["profile_id"]
            _require(profile_id not in profile_index, f"Tekrarlanan profil kimliği: {profile_id}.")
            profile_index[profile_id] = food, profile
    return catalog, food_index, profile_index


def load_catalog() -> dict:
    """Doğrulanmış kataloğun bağımsız bir kopyasını döndür."""
    catalog, _, _ = _read_catalog(CATALOG_PATH)
    return deepcopy(catalog)


def list_foods() -> list[dict]:
    """Profilsiz yemekler dahil katalogdaki yemekleri listele."""
    catalog, _, _ = _read_catalog(CATALOG_PATH)
    return deepcopy(catalog["foods"])


def get_food(food_id: str) -> dict:
    """Yemeği tam kimliğiyle bul."""
    _, foods, _ = _read_catalog(CATALOG_PATH)
    if not isinstance(food_id, str) or food_id not in foods:
        raise FoodNotFoundError(f"Bilinmeyen yemek kimliği: {food_id!r}.")
    return deepcopy(foods[food_id])


def _find_profile(profiles, profile_id):
    if not isinstance(profile_id, str) or profile_id not in profiles:
        raise ProfileNotFoundError(f"Bilinmeyen besin profili: {profile_id!r}.")
    return profiles[profile_id]


def get_profile(profile_id: str) -> dict:
    """Tam profil kimliğiyle profili ve bağlı yemek kimliğini döndür."""
    _, _, profiles = _read_catalog(CATALOG_PATH)
    food, profile = _find_profile(profiles, profile_id)
    return {**deepcopy(profile), "food_id": food["food_id"]}


def calculate_nutrition(profile_id: str, portion_g: int | float) -> dict:
    """Açıkça seçilen profilin besin değerlerini yenilebilir gramaja ölçekle."""
    if not _finite_number(portion_g) or portion_g <= 0:
        raise InvalidPortionError("Porsiyon gramajı pozitif ve sonlu bir sayı olmalı.")

    catalog, _, profiles = _read_catalog(CATALOG_PATH)
    food, profile = _find_profile(profiles, profile_id)
    reference = profile["nutrients"]
    factor = portion_g / profile["basis_g"]
    scaled = {}
    for key, value in reference.items():
        result = None if value is None else value * factor
        if result is not None and (not isfinite(result) or (value > 0 and result == 0)):
            raise InvalidPortionError(f"Porsiyon hesabı sayısal aralığın dışında: {key}.")
        scaled[key] = result

    source = profile["source"]
    return {
        "food_id": food["food_id"],
        "profile_id": profile_id,
        "food_name_tr": food["name_tr"],
        "food_name_en": food["name_en"],
        "profile_name_tr": profile["name_tr"],
        "profile_name_en": profile["name_en"],
        "portion_g": portion_g,
        "reference_basis_g": profile["basis_g"],
        "edible_basis": profile["edible_basis"],
        "nutrients": scaled,
        "reference_nutrients": reference.copy(),
        "catalog_version": catalog["catalog_version"],
        "preparation": profile["preparation"],
        "match_scope": profile["match_scope"],
        "limitations": profile["limitations"],
        "source_verification": profile["source_verification"],
        "requires_user_confirmation": profile["requires_user_confirmation"],
        "source": deepcopy({**catalog["sources"][source["source_id"]], **source}),
    }
