"""In-process HTTP tests for catalog browsing and confirmed nutrition calculation."""

from io import BytesIO
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app import main
from app.routers import food
from app.services import nutrition
from app.services.food_classifier import EXPECTED_25_CLASSES


CATALOG = "/api/food/catalog"
CALCULATE = "/api/food/nutrition/calculate"
BAKLAVA = "baklava_usda_mixed_nuts"
SARMA = "yaprak_sarma_rice_meatless"
RICE = "pirinc_pilavi_white_rice_butter"
VALID = {"profile_id": BAKLAVA, "portion_g": 150, "confirmed": True}
KEYS = ("energy_kcal", "protein_g", "carbs_total_g", "fat_g", "fiber_g")
PROFILE_IDS = {
    BAKLAVA, SARMA, RICE, "enginar_plain_boiled", "ispanak_plain_cooked_oil",
    "kuru_fasulye_white_beans_fat_added", "taze_fasulye_plain_cooked_oil",
}


def forbidden(*args, **kwargs):
    pytest.fail("Bu çağrı model, ağ veya hesaplama gerektirmemeli.")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "FoodClassifierService", forbidden)
    monkeypatch.setattr(food, "recognize_food", forbidden)
    return TestClient(main.app)


def test_catalog_contract(client):
    response = client.get(CATALOG)
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {
        "schema_version", "catalog_version", "reference_basis_g", "nutrient_definitions", "foods",
    }
    assert data["schema_version"] == "1.0.0"
    assert data["catalog_version"] == "1.3.0"
    assert data["reference_basis_g"] == 100
    assert set(data["nutrient_definitions"]) == {*KEYS, "carbs_available_g"}
    linked_foods = [item for item in data["foods"] if item["model_class"] is not None]
    assert {item["model_class"]: item["food_id"] for item in linked_foods} == {
        label: label for label in EXPECTED_25_CLASSES
    }
    profiles = []
    for item in data["foods"]:
        assert item["nutrition_available"] is bool(item["profiles"])
        profiles.extend(item["profiles"])
    assert PROFILE_IDS <= {profile["profile_id"] for profile in profiles}
    assert len(data["foods"]) == 91
    assert len(profiles) == 89
    assert sum(item["model_class"] is None for item in data["foods"]) == 66
    foods = {item["food_id"]: item for item in data["foods"]}
    assert "Stuffed vine leaves" in foods["yaprak_sarma"]["aliases"]
    assert "Peperonlu pizza" in foods["pepperonili_pizza"]["aliases"]
    assert "Lasagne with meat" in foods["ev_usulu_etli_lazanya"]["aliases"]
    assert len(foods["sushi"]["profiles"]) == len(foods["latte"]["profiles"]) == 3
    assert len(foods["siyah_cay"]["profiles"]) == 4
    assert len(foods["cikolatali_puding"]["profiles"]) == 2
    for profile in profiles:
        assert profile["requires_user_confirmation"] is True
        assert profile["limitations"] and profile["preparation"]
        assert profile["basis_g"] == 100
        assert profile["nutrients"]["carbs_available_g"] is None
        source = profile["source"]
        assert source["license"] == "CC0-1.0"
        assert source["source_record_id"] == source["fndds_food_code"]
        assert source["source_url"].startswith("https://")
        assert source["attribution"] and source["source_release"]
        assert "source_file" not in source
    assert str(nutrition.CATALOG_PATH.parent) not in response.text


def test_catalog_accepts_foods_without_classifier_links(client, monkeypatch, tmp_path):
    catalog = nutrition.load_catalog()
    original_food_count = len(catalog["foods"])
    for food_id in ("pilot_pizza", "pilot_soup"):
        catalog["foods"].append({
            "food_id": food_id,
            "model_class": None,
            "name_tr": "Deneme yemeği",
            "name_en": "Test dish",
            "aliases": [],
            "nutrition_available": False,
            "profiles": [],
        })
    path = tmp_path / "foods.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.setattr(nutrition, "CATALOG_PATH", path)

    response = client.get(CATALOG)
    assert response.status_code == 200
    foods = response.json()["foods"]
    assert [item["model_class"] for item in foods[:25]] == EXPECTED_25_CLASSES
    assert [(item["food_id"], item["model_class"]) for item in foods[original_food_count:]] == [
        ("pilot_pizza", None), ("pilot_soup", None),
    ]
    calculation = client.post(CALCULATE, json=VALID)
    assert calculation.status_code == 200
    assert calculation.json()["nutrients"]["energy_kcal"] == 660


@pytest.mark.parametrize(
    "food_id,code,reference",
    [
        ("pepperonili_pizza", "58106555", (282, 11.74, 31.98, 11.91, 2.30)),
        ("cig_muz", "63107010", (97, 0.74, 22.71, 0.28, 1.70)),
        ("suda_konserve_ton_baligi", "26155110", (85, 19, 0.08, 0.94, 0)),
        ("sushi", "58151200", (103, 6.88, 15.3, 1.28, 0.7)),
        ("siyah_cay", "92308000", (32, 0, 7.94, 0.02, 0)),
        ("siyah_cay", "92308020", (1, 0, 0.30, 0, 0)),
        ("cikolatali_puding", "13220220", (76, 3.48, 10.48, 2.16, 0.50)),
        ("hamsi", "26101110", (210, 28.89, 0, 9.71, 0)),
    ],
)
@pytest.mark.parametrize("grams", [100, 175.5])
def test_new_catalog_profiles_use_fndds_reference(client, food_id, code, reference, grams):
    profile_id = f"{food_id}_fndds_{code}"
    response = client.post(CALCULATE, json={**VALID, "profile_id": profile_id, "portion_g": grams})
    assert response.status_code == 200
    result = response.json()
    assert result["food_id"] == food_id
    assert result["catalog_version"] == "1.3.0"
    assert result["source"]["source_record_id"] == code
    assert result["source"]["fdc_id"] is None
    assert result["reference_basis_g"] == 100
    assert result["reference_nutrients"]["carbs_available_g"] is None
    assert result["nutrients"]["carbs_available_g"] is None
    assert tuple(result["reference_nutrients"][k] for k in KEYS) == reference
    assert tuple(result["nutrients"][k] for k in KEYS) == pytest.approx(
        tuple(value * grams / 100 for value in reference)
    )


@pytest.mark.parametrize(
    "profile_id, grams, expected",
    [
        (BAKLAVA, 150, (660, 9.87, 56.325, 44.01, 3.75)),
        (SARMA, 200, (336, 4.56, 27.76, 23.90, 6.20)),
        (RICE, 50, (73.5, 1.31, 13.60, 1.305, 0.20)),
    ],
)
def test_calculation_examples(client, profile_id, grams, expected):
    response = client.post(CALCULATE, json={**VALID, "profile_id": profile_id, "portion_g": grams})
    assert response.status_code == 200
    data = response.json()
    assert data["profile_id"] == profile_id
    assert data["portion_g"] == grams
    assert data["reference_basis_g"] == 100
    assert data["catalog_version"] == "1.3.0"
    assert tuple(data["nutrients"][key] for key in KEYS) == pytest.approx(expected)
    assert data["nutrients"]["carbs_available_g"] is None
    assert data["reference_nutrients"] == nutrition.get_profile(profile_id)["nutrients"]
    assert data["reference_nutrients"] != data["nutrients"]
    assert data["food_name_tr"] and data["profile_name_tr"] and data["limitations"]
    assert data["source"]["original_food_description"]
    assert "fotoğraftan ölçülmez" in data["estimate_note"]
    assert "source_file" not in data["source"]


@pytest.mark.parametrize("profile_id", sorted(PROFILE_IDS))
def test_all_profiles_can_be_calculated(client, profile_id):
    response = client.post(CALCULATE, json={**VALID, "profile_id": profile_id, "portion_g": 100})
    assert response.status_code == 200
    data = response.json()
    assert data["nutrients"] == data["reference_nutrients"]
    assert data["nutrients"]["carbs_available_g"] is None


@pytest.mark.parametrize("grams", [0.01, 10000, 12.5])
def test_accepted_amounts(client, grams):
    response = client.post(CALCULATE, json={**VALID, "portion_g": grams})
    assert response.status_code == 200
    assert response.json()["nutrients"]["energy_kcal"] == pytest.approx(440 * grams / 100)


@pytest.mark.parametrize("grams", [0.009, 10000.01, 0, -1, None, True, False, "150", "abc", "12,5"])
def test_invalid_amounts(client, monkeypatch, grams):
    monkeypatch.setattr(food, "calculate_nutrition", forbidden)
    response = client.post(CALCULATE, json={**VALID, "portion_g": grams})
    assert response.status_code == 422


@pytest.mark.parametrize("raw", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_nonfinite_amount_does_not_break_error_serialization(client, monkeypatch, raw):
    monkeypatch.setattr(food, "calculate_nutrition", forbidden)
    response = client.post(
        CALCULATE,
        content=f'{{"profile_id":"{BAKLAVA}","portion_g":{raw},"confirmed":true}}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "portion_g"]


@pytest.mark.parametrize(
    "raw, status, expected",
    [
        ("9" * 5000, 400, {"detail": "There was an error parsing the body"}),
        ("9" * 400, 422, {"detail": [{
            "loc": ["body", "portion_g"], "msg": "Input should be a valid number", "type": "float_type",
        }]}),
    ],
    ids=["5000-digit-integer", "400-digit-integer"],
)
def test_raw_large_integer_errors(client, monkeypatch, raw, status, expected):
    monkeypatch.setattr(food, "calculate_nutrition", forbidden)
    prefix = f'{{"profile_id":"{BAKLAVA}","portion_g":'
    response = client.post(
        CALCULATE,
        content=prefix + raw + ',"confirmed":true}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == status
    assert response.json() == expected


def test_malformed_json_returns_validation_list(client, monkeypatch):
    monkeypatch.setattr(food, "calculate_nutrition", forbidden)
    response = client.post(CALCULATE, content="{", headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json() == {"detail": [{
        "loc": ["body", 1], "msg": "JSON decode error", "type": "json_invalid",
    }]}


def test_openapi_nutrition_error_models_match_runtime(client, monkeypatch, tmp_path):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    spec = response.json()
    paths = spec["paths"]
    catalog = paths[CATALOG]["get"]["responses"]
    calculation = paths[CALCULATE]["post"]["responses"]
    assert set(catalog) == {"200", "500"}
    assert set(calculation) == {"200", "400", "404", "422", "500"}

    def resolve(schema):
        if "$ref" not in schema:
            return schema
        prefix, name = schema["$ref"].rsplit("/", 1)
        assert prefix == "#/components/schemas"
        return spec["components"]["schemas"][name]

    def detail_schema(responses, status):
        schema = resolve(responses[status]["content"]["application/json"]["schema"])
        assert schema["required"] == ["detail"]
        return resolve(schema["properties"]["detail"])

    def check_service_detail(schema, codes, response):
        assert set(schema["required"]) == {"code", "message"}
        properties = schema["properties"]
        code = properties["code"]
        assert code["type"] == properties["message"]["type"] == "string"
        assert set(code["enum"] if "enum" in code else [code["const"]]) == codes
        detail = response.json()["detail"]
        assert set(detail) == {"code", "message"}
        assert detail["code"] in codes and isinstance(detail["message"], str)

    assert detail_schema(calculation, "400")["type"] == "string"
    unknown = client.post(CALCULATE, json={**VALID, "profile_id": "unknown"})
    assert unknown.status_code == 404
    check_service_detail(detail_schema(calculation, "404"), {"profile_not_found", "food_not_found"}, unknown)

    alternatives = [resolve(item) for item in detail_schema(calculation, "422")["anyOf"]]
    array = next(item for item in alternatives if item["type"] == "array")
    issue = resolve(array["items"])
    assert set(issue["required"]) == {"loc", "msg", "type"}
    assert issue["properties"]["loc"]["type"] == "array"
    assert {s["type"] for s in issue["properties"]["loc"]["items"]["anyOf"]} == {"string", "integer"}
    assert issue["properties"]["msg"]["type"] == issue["properties"]["type"]["type"] == "string"
    invalid = client.post(CALCULATE, json={**VALID, "confirmed": False})
    assert invalid.status_code == 422
    issue_body, = invalid.json()["detail"]
    assert set(issue_body) == {"loc", "msg", "type"}
    assert issue_body["loc"] == ["body", "confirmed"]

    def reject_portion(*args):
        raise nutrition.InvalidPortionError("internal message")

    with monkeypatch.context() as patch:
        patch.setattr(food, "calculate_nutrition", reject_portion)
        service_error = client.post(CALCULATE, json=VALID)
        assert service_error.status_code == 422
        obj = next(item for item in alternatives if item["type"] == "object")
        check_service_detail(obj, {"invalid_portion"}, service_error)

    monkeypatch.setattr(nutrition, "CATALOG_PATH", tmp_path / "missing.json")
    for documented, actual in ((catalog, client.get(CATALOG)), (calculation, client.post(CALCULATE, json=VALID))):
        assert actual.status_code == 500
        check_service_detail(detail_schema(documented, "500"), {"nutrition_catalog_unavailable"}, actual)


def test_openapi_success_and_existing_route_contracts(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    spec = response.json()
    paths = spec["paths"]
    schemas = spec["components"]["schemas"]
    request = paths[CALCULATE]["post"]["requestBody"]
    assert request["required"] is True
    assert request["content"]["application/json"]["schema"]["$ref"].endswith("/NutritionCalculationRequest")
    contract = schemas["NutritionCalculationRequest"]
    assert set(contract["required"]) == set(VALID)
    assert contract["additionalProperties"] is False
    props = contract["properties"]
    assert props["profile_id"]["type"] == "string"
    assert props["portion_g"]["type"] == "number"
    assert (props["portion_g"]["minimum"], props["portion_g"]["maximum"]) == (0.01, 10000)
    assert props["confirmed"]["type"] == "boolean" and props["confirmed"]["const"] is True

    for path, method, model in (
        (CATALOG, "get", "NutritionCatalogResponse"),
        (CALCULATE, "post", "NutritionCalculationResponse"),
        ("/api/food/analyze", "post", "FoodAnalysisResponse"),
        ("/api/chat/send", "post", "ChatResponse"),
    ):
        assert set(paths[path]) == {method}
        success = paths[path][method]["responses"]["200"]["content"]["application/json"]["schema"]
        assert success["$ref"] == f"#/components/schemas/{model}"
        assert model in schemas
    for model, key in (
        ("NutritionValues", "carbs_available_g"),
        ("NutritionSource", "fdc_id"),
        ("FoodAnalysisResponse", "calories"),
    ):
        assert "null" in {s["type"] for s in schemas[model]["properties"][key]["anyOf"]}


@pytest.mark.parametrize("confirmed", [False, None, "true", 1, 0])
def test_invalid_confirmation_does_not_call_service(client, monkeypatch, confirmed):
    monkeypatch.setattr(food, "calculate_nutrition", forbidden)
    assert client.post(CALCULATE, json={**VALID, "confirmed": confirmed}).status_code == 422


@pytest.mark.parametrize("key", list(VALID))
def test_required_fields(client, monkeypatch, key):
    monkeypatch.setattr(food, "calculate_nutrition", forbidden)
    body = {**VALID}
    del body[key]
    assert client.post(CALCULATE, json=body).status_code == 422


@pytest.mark.parametrize("profile_id", ["", "  ", None, 1, True])
def test_invalid_profile_id(client, monkeypatch, profile_id):
    monkeypatch.setattr(food, "calculate_nutrition", forbidden)
    assert client.post(CALCULATE, json={**VALID, "profile_id": profile_id}).status_code == 422


@pytest.mark.parametrize("profile_id", ["unknown", "asure", "Baklava", "baklava", BAKLAVA.upper()])
def test_unknown_profile_id(client, profile_id):
    response = client.post(CALCULATE, json={**VALID, "profile_id": profile_id})
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "profile_not_found"


@pytest.mark.parametrize("field", ["nutrients", "reference_nutrients", "factor", "portion_ml"])
def test_rejects_extra_client_fields(client, monkeypatch, field):
    monkeypatch.setattr(food, "calculate_nutrition", forbidden)
    response = client.post(CALCULATE, json={**VALID, field: 123})
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "extra_forbidden"


@pytest.mark.parametrize("invalid_catalog", [False, True])
def test_catalog_error_is_controlled(client, monkeypatch, tmp_path, invalid_catalog):
    path = tmp_path / "private-missing-catalog.json"
    if invalid_catalog:
        path.write_text("{", encoding="utf-8")
    monkeypatch.setattr(nutrition, "CATALOG_PATH", path)
    for response in (client.get(CATALOG), client.post(CALCULATE, json=VALID)):
        assert response.status_code == 500
        assert response.json()["detail"]["code"] == "nutrition_catalog_unavailable"
        assert path.name not in response.text
        assert "Traceback" not in response.text


@pytest.mark.parametrize(
    "error, status, code",
    [(nutrition.InvalidPortionError, 422, "invalid_portion"),
     (nutrition.FoodNotFoundError, 404, "food_not_found")],
)
def test_maps_service_errors(client, monkeypatch, error, status, code):
    def fail(*args):
        raise error("internal message")

    monkeypatch.setattr(food, "calculate_nutrition", fail)
    response = client.post(CALCULATE, json=VALID)
    assert response.status_code == status
    assert response.json()["detail"]["code"] == code
    assert "internal message" not in response.text


@pytest.mark.parametrize("food_id", ["baklava", "yaprak_sarma"])
def test_analyze_does_not_calculate_or_require_catalog(client, monkeypatch, tmp_path, food_id):
    monkeypatch.setattr(nutrition, "CATALOG_PATH", tmp_path / "no-catalog.json")
    monkeypatch.setattr(food.settings, "food_analysis_mode", "mobilenet_only")
    monkeypatch.setattr(main.app.state, "food_classifier", SimpleNamespace(predict=lambda _: {}), raising=False)
    prediction = SimpleNamespace(
        predicted_class=food_id, display_name=food_id, confidence=0.95,
        energy_score=5.0, top3_predictions=[],
    )
    monkeypatch.setattr(food, "validate_mobilenet_output", lambda _: prediction)
    monkeypatch.setattr(food, "calculate_nutrition", forbidden)
    buffer = BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, "PNG")
    response = client.post("/api/food/analyze", files={"image": ("food.png", buffer.getvalue(), "image/png")})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "predicted" and data["food_name"] == food_id
    assert all(data[field] is None for field in ("calories", "protein", "carbs", "fat", "fiber"))
