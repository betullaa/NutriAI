"""Integrity checks for the bundled nutrition catalog, without loading models."""
import ast
import json
import math
import re
from pathlib import Path

import pytest


APP = Path(__file__).resolve().parents[1] / "app"
SOURCE = "usda_fndds_2021_2023"
NUTRIENT_KEYS = ("energy_kcal", "protein_g", "carbs_total_g", "fat_g", "fiber_g")
# food_id, profile suffix, FNDDS code, verified FDC ID, five source values
REFERENCES = [
    ("baklava", "usda_mixed_nuts", "53441110", 2708044, (440, 6.58, 37.55, 29.34, 2.50)),
    ("yaprak_sarma", "rice_meatless", "58161510", 2709064, (168, 2.28, 13.88, 11.95, 3.10)),
    ("enginar", "plain_boiled", "75100750", None, (53, 2.89, 11.95, 0.34, 5.70)),
    ("ispanak", "plain_cooked_oil", "72125217", None, (63, 3.31, 3.01, 4.10, 1.80)),
    ("kuru_fasulye", "white_beans_fat_added", "41101110", None, (188, 9.04, 23.32, 6.83, 5.90)),
    ("pirinc_pilavi", "white_rice_butter", "56205004", None, (147, 2.62, 27.20, 2.61, 0.40)),
    ("taze_fasulye", "plain_cooked_oil", "75205044", None, (68, 1.99, 7.47, 3.31, 3.00)),
]


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON object key")
    return result


@pytest.fixture(scope="module")
def catalog():
    raw = (APP / "data" / "foods.v1.json").read_text(encoding="utf-8")
    return json.loads(raw, parse_constant=reject_constant, object_pairs_hook=unique_object)


def test_catalog_versions_and_nutrient_definitions(catalog):
    assert catalog["schema_version"] == "1.0.0"
    assert catalog["catalog_version"] == "1.3.0"
    assert catalog["reference_basis_g"] == 100
    definitions = catalog["nutrient_definitions"]
    expected = dict(zip(NUTRIENT_KEYS, (1008, 1003, 1005, 1004, 1079)))
    expected["carbs_available_g"] = None
    assert definitions.keys() == expected.keys()
    for key, fdc_id in expected.items():
        assert definitions[key]["fdc_nutrient_id"] == fdc_id
        assert definitions[key]["unit"] == ("kcal" if key == "energy_kcal" else "g")
        assert definitions[key]["name_tr"]
        if fdc_id is not None:
            assert definitions[key]["source_name"]


def test_catalog_foods_match_classifier_without_importing_it(catalog):
    tree = ast.parse((APP / "services" / "food_classifier.py").read_text(encoding="utf-8"))
    classes = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "EXPECTED_25_CLASSES"
                for target in node.targets)
    )
    foods = catalog["foods"]
    assert len(foods) == len({food["food_id"] for food in foods})
    assert {food["model_class"]: food["food_id"] for food in foods
            if food["model_class"] is not None} == {label: label for label in classes}
    assert len(set(classes)) == 25
    for food in foods:
        assert food["name_tr"].strip() and food["name_en"].strip()
        assert isinstance(food["aliases"], list)
        assert all(isinstance(alias, str) and alias.strip() for alias in food["aliases"])
        assert isinstance(food["profiles"], list)
        assert food["nutrition_available"] is bool(food["profiles"])
    profiles = [profile for food in foods for profile in food["profiles"]]
    assert len(profiles) == len({profile["profile_id"] for profile in profiles})


def test_catalog_scope_and_source_integrity(catalog):
    foods = catalog["foods"]
    profiles = [profile for food in foods for profile in food["profiles"]]
    independent = [food for food in foods if food["model_class"] is None]
    assert (len(foods), len(profiles), len(independent)) == (91, 89, 66)
    assert sum(not food["profiles"] for food in foods) == 17
    assert len({p["source"]["fndds_food_code"] for p in profiles}) == 89
    for food in independent:
        assert food["profiles"]
        for profile in food["profiles"]:
            source = profile["source"]
            code = source["fndds_food_code"]
            assert re.fullmatch(r"[0-9]{8}", code)
            assert profile["profile_id"] == f'{food["food_id"]}_fndds_{code}'
            assert profile["basis_g"] == 100
            assert profile["source_verification"] == "verified"
            assert profile["requires_user_confirmation"] is True
            assert profile["nutrients"]["carbs_available_g"] is None
            assert source["source_id"] == SOURCE
            assert source["source_record_id"] == code
            assert source["fdc_id"] is None
            assert source["source_url"] == "https://fdc.nal.usda.gov/download-datasets/"


@pytest.mark.parametrize("food_id,suffix,code,fdc_id,values", REFERENCES)
def test_verified_profile(catalog, food_id, suffix, code, fdc_id, values):
    food = next(food for food in catalog["foods"] if food["food_id"] == food_id)
    profile, = food["profiles"]
    assert profile["profile_id"] == f"{food_id}_{suffix}"
    assert profile["basis_g"] == 100
    assert profile["edible_basis"] == "ready_to_eat_edible_portion"
    assert profile["source_verification"] == "verified"
    assert profile["match_scope"] == ("general_reference" if fdc_id else "specific_variant")
    assert profile["requires_user_confirmation"] is True
    for key in ("name_tr", "name_en", "preparation", "limitations"):
        assert profile[key].strip()

    nutrients = profile["nutrients"]
    assert nutrients.keys() == {*NUTRIENT_KEYS, "carbs_available_g"}
    assert nutrients["carbs_available_g"] is None
    for key, value in zip(NUTRIENT_KEYS, values):
        actual = nutrients[key]
        assert type(actual) in (int, float)
        assert math.isfinite(actual) and actual >= 0
        assert actual == value

    source = profile["source"]
    assert source["source_id"] == SOURCE
    assert re.fullmatch(r"[0-9]{8}", source["fndds_food_code"])
    assert source["source_record_id"] == source["fndds_food_code"] == code
    assert source["fdc_id"] == fdc_id
    assert source["original_food_description"].strip()
    assert source["source_file"] == "2021-2023 FNDDS At A Glance - FNDDS Nutrient Values.xlsx"
    if fdc_id:
        assert source["source_url"] == f"https://fdc.nal.usda.gov/food-details/{fdc_id}/nutrients"
    else:
        assert source["source_url"].startswith("https://www.ars.usda.gov/")


def test_canned_drained_anchovy_profile_is_not_generalized(catalog):
    food = next(food for food in catalog["foods"] if food["food_id"] == "hamsi")
    profile, = food["profiles"]
    assert food["model_class"] == "hamsi" and food["nutrition_available"] is True
    assert profile["profile_id"] == "hamsi_fndds_26101110"
    assert profile["source"]["source_record_id"] == "26101110"
    assert profile["source"]["fdc_id"] is None
    assert profile["match_scope"] == "specific_variant"
    assert profile["requires_user_confirmation"] is True
    assert "süzülmüş" in profile["name_tr"] and "hamsi tava" in profile["limitations"]
    assert tuple(profile["nutrients"][key] for key in NUTRIENT_KEYS) == (210, 28.89, 0, 9.71, 0)
    assert profile["nutrients"]["carbs_available_g"] is None


def test_catalog_sources(catalog):
    assert set(catalog["sources"]) == {SOURCE}
    source = catalog["sources"][SOURCE]
    assert source["source_release"] == "FNDDS 2021–2023 At A Glance (2024-10)"
    assert source["license"] == "CC0-1.0"
    assert "U.S. Department of Agriculture" in source["attribution"]
    assert source["method"] == "published_survey_composition"
