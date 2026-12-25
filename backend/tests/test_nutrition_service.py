"""Service tests using the bundled catalog and isolated temporary fixtures."""

import json
import sys

import pytest

from app.services import nutrition


BAKLAVA = "baklava_usda_mixed_nuts"
RICE = "pirinc_pilavi_white_rice_butter"
SARMA = "yaprak_sarma_rice_meatless"
KEYS = ("energy_kcal", "protein_g", "carbs_total_g", "fat_g", "fiber_g")


@pytest.fixture
def use_temp_catalog(monkeypatch, tmp_path):
    catalog = nutrition.load_catalog()
    path = tmp_path / "foods.json"
    monkeypatch.setattr(nutrition, "CATALOG_PATH", path)

    def write(value):
        path.write_text(json.dumps(value), encoding="utf-8")

    return catalog, path, write


def test_load_catalog_from_another_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    catalog = nutrition.load_catalog()
    assert catalog["catalog_version"] == "1.1.0"
    foods = nutrition.list_foods()
    assert len({food["food_id"] for food in foods}) == len(foods)
    assert {BAKLAVA, SARMA, RICE} <= {p["profile_id"] for food in foods for p in food["profiles"]}


def test_search_and_absence():
    assert nutrition.get_food("baklava")["name_tr"] == "Baklava"
    assert nutrition.get_food("asure")["profiles"] == []
    assert nutrition.get_profile(BAKLAVA)["food_id"] == "baklava"
    with pytest.raises(nutrition.FoodNotFoundError):
        nutrition.get_food("Baklava")
    with pytest.raises(nutrition.ProfileNotFoundError):
        nutrition.get_profile("asure")
    with pytest.raises(nutrition.ProfileNotFoundError):
        nutrition.calculate_nutrition("baklava", 100)


def test_missing_and_malformed_catalog(use_temp_catalog):
    _, path, _ = use_temp_catalog
    with pytest.raises(nutrition.NutritionCatalogError, match="okunamadı"):
        nutrition.load_catalog()
    for raw in (b"{", b"\xff", b'{"foods": [], "foods": []}', b'{"number": Infinity}'):
        path.write_bytes(raw)
        with pytest.raises(nutrition.NutritionCatalogError, match="okunamadı"):
            nutrition.load_catalog()


@pytest.mark.parametrize(
    "change, message",
    [
        ("schema", "şeması"),
        ("food", "tekrarlanan yemek"),
        ("profile", "Tekrarlanan profil"),
        ("availability", "bulunabilirliği"),
        ("basis", "100 g"),
        ("source", "kaynak kimliği"),
        ("record", "FNDDS"),
        ("confirmation", "kullanıcı onayı"),
    ],
)
def test_catalog_validation(use_temp_catalog, change, message):
    catalog, _, write = use_temp_catalog
    food = next(f for f in catalog["foods"] if f["food_id"] == "baklava")
    profile = food["profiles"][0]
    changes = {
        "schema": lambda: catalog.update(schema_version="2.0.0"),
        "food": lambda: catalog["foods"].append(food),
        "profile": lambda: food["profiles"].append(profile),
        "availability": lambda: food.update(nutrition_available=False),
        "basis": lambda: profile.update(basis_g=50),
        "source": lambda: profile["source"].update(source_id="missing"),
        "record": lambda: profile["source"].update(fndds_food_code=53441110),
        "confirmation": lambda: profile.update(requires_user_confirmation=False),
    }
    changes[change]()
    write(catalog)
    with pytest.raises(nutrition.NutritionCatalogError, match=message):
        nutrition.load_catalog()


@pytest.mark.parametrize("value", [-1, True, False, "440", None, float("nan"), float("inf"), 10**400])
def test_catalog_rejects_invalid_nutrients(use_temp_catalog, value):
    catalog, _, write = use_temp_catalog
    catalog["foods"][1]["profiles"][0]["nutrients"]["energy_kcal"] = value
    write(catalog)
    with pytest.raises(nutrition.NutritionCatalogError, match="energy_kcal|Geçersiz JSON"):
        nutrition.load_catalog()


@pytest.mark.parametrize("model_class", ["", "Pizza Class", 25, "baklava"])
def test_catalog_rejects_invalid_or_duplicate_model_class(use_temp_catalog, model_class):
    catalog, _, write = use_temp_catalog
    food = next(food for food in catalog["foods"] if food["food_id"] == "asure")
    food["model_class"] = model_class
    write(catalog)

    with pytest.raises(nutrition.NutritionCatalogError, match="model sınıfı"):
        nutrition.load_catalog()


def test_cache_is_reused_and_results_are_isolated(use_temp_catalog):
    catalog, path, write = use_temp_catalog
    write(catalog)
    nutrition.load_catalog()["sources"].clear()
    nutrition.list_foods().clear()
    nutrition.get_food("baklava")["profiles"].clear()
    nutrition.get_profile(BAKLAVA)["nutrients"]["energy_kcal"] = 0
    result = nutrition.calculate_nutrition(BAKLAVA, 100)
    result["source"].clear()
    result["reference_nutrients"].clear()
    path.unlink()
    assert nutrition.list_foods() == catalog["foods"]
    assert nutrition.calculate_nutrition(BAKLAVA, 100)["nutrients"]["energy_kcal"] == 440


@pytest.mark.parametrize(
    "profile_id, grams, expected",
    [
        (BAKLAVA, 150, (660, 9.87, 56.325, 44.01, 3.75)),
        (SARMA, 200, (336, 4.56, 27.76, 23.90, 6.20)),
        (RICE, 50, (73.5, 1.31, 13.60, 1.305, 0.20)),
        (BAKLAVA, 12.5, (55, 0.8225, 4.69375, 3.6675, 0.3125)),
    ],
)
def test_reference_examples(profile_id, grams, expected):
    result = nutrition.calculate_nutrition(profile_id, grams)
    assert result["portion_g"] == grams
    assert tuple(result["nutrients"][k] for k in KEYS) == pytest.approx(expected)
    assert result["nutrients"]["carbs_available_g"] is None


def test_all_profiles_scale_without_changing_references():
    checked = []
    for food in nutrition.list_foods():
        for profile in food["profiles"]:
            profile_id = profile["profile_id"]
            checked.append(profile_id)
            reference = profile["nutrients"]
            assert nutrition.calculate_nutrition(profile_id, 100)["nutrients"] == reference
            result = nutrition.calculate_nutrition(profile_id, 175)
            assert result["reference_nutrients"] == reference
            assert result["food_id"] == food["food_id"]
            assert result["reference_basis_g"] == 100
            assert result["nutrients"]["carbs_available_g"] is None
            assert tuple(result["nutrients"][k] for k in KEYS) == pytest.approx(
                tuple(reference[k] * 1.75 for k in KEYS)
            )
            assert nutrition.get_profile(profile_id)["nutrients"] == reference
    assert len(checked) == 51


def test_future_profile_and_zero_nutrient(use_temp_catalog):
    catalog, _, write = use_temp_catalog
    food = catalog["foods"][1]
    profile = food["profiles"][0]
    new_profile = {**profile, "profile_id": "test_zero_fiber"}
    new_profile["nutrients"] = {**profile["nutrients"], "fiber_g": 0}
    food["profiles"].append(new_profile)
    write(catalog)
    assert nutrition.calculate_nutrition("test_zero_fiber", 125)["nutrients"]["fiber_g"] == 0


def test_source_and_profile_metadata():
    result = nutrition.calculate_nutrition(BAKLAVA, 150)
    profile = nutrition.get_profile(BAKLAVA)
    for key in ("preparation", "match_scope", "limitations", "requires_user_confirmation"):
        assert result[key] == profile[key]
    assert result["catalog_version"] == "1.1.0"
    assert result["food_name_tr"] == "Baklava"
    assert result["profile_name_tr"] == profile["name_tr"]
    source = result["source"]
    assert all(source[key] == value for key, value in profile["source"].items())
    assert source["license"] == "CC0-1.0"
    assert source["attribution"] and source["source_release"]


@pytest.mark.parametrize(
    "grams",
    [0, -1, None, True, False, float("nan"), float("inf"), -float("inf"),
     "abc", "100", "12,5", 10**400, sys.float_info.max, 5e-324],
    ids=["zero", "negative", "none", "true", "false", "nan", "infinity",
         "negative-infinity", "text", "numeric-text", "decimal-comma",
         "huge-integer", "overflow", "underflow"],
)
def test_invalid_portion(grams):
    with pytest.raises(nutrition.InvalidPortionError):
        nutrition.calculate_nutrition(BAKLAVA, grams)


@pytest.mark.parametrize("name", ["Baklava", "Yaprak Sarma", "Aşure"])
def test_legacy_photo_response_does_not_load_catalog(monkeypatch, tmp_path, name):
    monkeypatch.setattr(nutrition, "CATALOG_PATH", tmp_path / "missing.json")
    assert nutrition.get_nutrition_info(name) == dict.fromkeys(
        ("calories", "protein", "carbs", "fat", "fiber")
    )
