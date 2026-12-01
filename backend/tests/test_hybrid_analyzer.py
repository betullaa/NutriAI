"""
NutriAI Backend — Hibrit Yemek Tanıma Karar Motoru Birim Testleri.

Gerçek ağ bağlantısı, GPU veya model checkpoint dosyası kullanmadan:
1. Türkçe yemek adı normalizasyonunu (büyük/küçük harf, NFD/NFC bileşik karakterler,
   alt çizgi, tire, fazla boşluk),
2. 25 sınıfın tam kapsamasını, sıfır alias çakışmasını ve alt dizge eşleşmesi yapılmadığını,
3. Genel/belirsiz ('Dolma', 'Sarma', 'Köfte', 'Fasulye', 'Pilav' vb.) ve çoklu yemek
   ifadelerinin kesin eşleşme sayılmadığını,
4. S1–S9b karar tablosunun tamamını,
5. OOD kalibrasyon kancasının None, altı (<), eşitliği (==), üstü (>), negatif LogSumExp
   ve geçersiz NaN/Infinity değerlerindeki davranışını,
6. Bozuk MobileNet çıktılarının güvenli yönetimini ve S4/S5 ayrımını,
7. Sıralı çağrı düzenini ve model/besin çağrı sayılarını

deterministik olarak doğrular.
"""

import asyncio
import unicodedata

import httpx
from pydantic import ValidationError
import pytest

from app.config import Settings
from app.services.food_classifier import (
    DISPLAY_NAMES,
    EXPECTED_25_CLASSES,
    FoodClassifierError,
)
import app.services.hybrid_food_analyzer as hybrid_module
from app.services.hybrid_food_analyzer import (
    ALIAS_TO_25_CLASS,
    AMBIGUOUS_GENERIC_SET,
    RAW_CLASS_ALIASES,
    HybridCalibrationConfig,
    InvalidModelOutputError,
    LabelMatchKind,
    analyze_food_hybrid,
    analyze_food_ollama_only,
    match_ollama_to_25_classes,
    normalize_food_label,
    reconcile_predictions,
    validate_mobilenet_output,
)


@pytest.fixture(autouse=True)
def _block_real_network(monkeypatch):
    """Birim testlerinde gerçek HTTP bağlantılarını engeller."""

    async def _forbidden_async_request(self, request):
        raise AssertionError(f"Gerçek HTTP isteği yasaktır: {request.url}")

    def _forbidden_sync_request(self, request):
        raise AssertionError(f"Gerçek senkron HTTP isteği yasaktır: {request.url}")

    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", _forbidden_async_request
    )
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", _forbidden_sync_request
    )


def _sample_mobilenet_raw(
    predicted_class: str = "yaprak_sarma",
    display_name: str | None = None,
    confidence: float = 0.9991,
    energy_score: float = 9.7402,
) -> dict:
    """FoodClassifierService.predict() sözleşmesine uygun 3 öğeli ham MobileNet sözlüğü oluşturur."""
    canonical_top1_display = DISPLAY_NAMES.get(predicted_class, predicted_class)
    resolved_display = (
        display_name if display_name is not None else canonical_top1_display
    )
    fallback_candidates = [
        c for c in ("biber_dolmasi", "lahmacun", "baklava") if c != predicted_class
    ]
    second_class, third_class = fallback_candidates[0], fallback_candidates[1]
    second_conf = round(min(0.0005, max(0.0, (1.0 - confidence) * 0.6)), 4)
    if second_conf > confidence:
        second_conf = round(confidence * 0.5, 4)
    third_conf = round(min(0.0002, second_conf * 0.5), 4)

    return {
        "predicted_class": predicted_class,
        "display_name": resolved_display,
        "confidence": confidence,
        "energy_score": energy_score,
        "top3_predictions": [
            {
                "rank": 1,
                "class_name": predicted_class,
                "display_name": canonical_top1_display,
                "confidence": confidence,
            },
            {
                "rank": 2,
                "class_name": second_class,
                "display_name": DISPLAY_NAMES[second_class],
                "confidence": second_conf,
            },
            {
                "rank": 3,
                "class_name": third_class,
                "display_name": DISPLAY_NAMES[third_class],
                "confidence": third_conf,
            },
        ],
    }


# ── 1. Türkçe Normalizasyon ve Alias Bütünlüğü Testleri ──────────────────────


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("İçli Köfte", "icli kofte"),
        ("İÇLİ_KÖFTE", "icli kofte"),
        ("Ispanak", "ispanak"),
        ("ISPANAK", "ispanak"),
        ("  Hünkâr   Beğendi  ", "hunkar begendi"),
        ("çiğ-köfte", "cig kofte"),
        ('"Yaprak_Sarma."', "yaprak sarma"),
        (unicodedata.normalize("NFD", "İzmir Köftesi"), "izmir koftesi"),
        ("i\u0307çli köfte", "icli kofte"),
    ],
)
def test_normalize_food_label_handles_turkish_and_unicode_marks(
    raw_text: str,
    expected: str,
):
    """Türkçe büyük/küçük harf, NFD bileşik işaretler, alt çizgi ve boşluklar normalize edilir."""
    assert normalize_food_label(raw_text) == expected


def test_all_25_classes_supported_and_alias_table_has_no_collisions():
    """25 sınıfın tamamı kanonik kod ve Türkçe adlarıyla çakışmasız desteklenir."""
    assert set(RAW_CLASS_ALIASES.keys()) == set(EXPECTED_25_CLASSES)
    assert len(EXPECTED_25_CLASSES) == 25

    for class_code in EXPECTED_25_CLASSES:
        code_match = match_ollama_to_25_classes(class_code, class_code)
        assert code_match.kind == LabelMatchKind.EXACT_SAME_CLASS
        assert code_match.matched_class == class_code

        display_match = match_ollama_to_25_classes(DISPLAY_NAMES[class_code], class_code)
        assert display_match.kind == LabelMatchKind.EXACT_SAME_CLASS
        assert display_match.matched_class == class_code

    # Hiçbir kesin alias aynı zamanda genel/belirsiz kümede yer almamalıdır
    assert set(ALIAS_TO_25_CLASS.keys()).isdisjoint(AMBIGUOUS_GENERIC_SET)


def test_alias_builder_detects_cross_class_collision(monkeypatch):
    """İki farklı sınıfa aynı alias verilirse tablo doğrulayıcı ValueError fırlatır."""
    conflicting = dict(RAW_CLASS_ALIASES)
    conflicting["borek"] = ("borek", "ortak_ad")
    conflicting["gozleme"] = ("gozleme", "ortak_ad")
    monkeypatch.setattr(hybrid_module, "RAW_CLASS_ALIASES", conflicting)

    with pytest.raises(ValueError, match="Çakışmalı alias"):
        hybrid_module._build_verified_alias_tables()


@pytest.mark.parametrize(
    ("generic_name", "mn_class"),
    [
        ("Dolma", "yaprak_sarma"),
        ("Dolma", "biber_dolmasi"),
        ("Sarma", "yaprak_sarma"),
        ("Köfte", "icli_kofte"),
        ("Köfte", "izmir_kofte"),
        ("Köfte", "cig_kofte"),
        ("Fasulye", "kuru_fasulye"),
        ("Fasulye", "taze_fasulye"),
        ("Pilav", "pirinc_pilavi"),
        ("Balık", "hamsi"),
        ("Et yemeği", "et_sote"),
        ("Sebze yemeği", "ispanak"),
        ("Tatlı", "baklava"),
        ("Çorba", "asure"),
        ("Yemek", "lahmacun"),
    ],
)
def test_generic_food_terms_are_not_treated_as_exact_matches(
    generic_name: str,
    mn_class: str,
):
    """Genel şemsiye yemek adları hiçbir 25 sınıfla kesin eşleşme sayılmaz."""
    res = match_ollama_to_25_classes(generic_name, mn_class)
    assert res.kind == LabelMatchKind.AMBIGUOUS_OR_GENERIC
    assert res.matched_class is None


@pytest.mark.parametrize(
    "multi_or_uncertain_label",
    [
        "Kuru fasulye ve pirinç pilavı",
        "Lahmacun, ayran",
        "Börek / Gözleme",
        "Baklava veya kadayıf",
        "Mantı ya da erişte",
        "Yaprak sarma olabilir",
        "Karışık kebap tabağı",
        "Biber+dolması",
    ],
)
def test_multi_dish_or_hedged_expressions_are_not_exact_matches(
    multi_or_uncertain_label: str,
):
    """Birden fazla yemek veya olasılık/belirsizlik içeren ifadeler kesin eşleşme sayılmaz."""
    res = match_ollama_to_25_classes(multi_or_uncertain_label, "kuru_fasulye")
    assert res.kind == LabelMatchKind.AMBIGUOUS_OR_GENERIC


@pytest.mark.parametrize(
    ("non_25_dish", "mn_class"),
    [
        ("Kandil Simidi", "simit"),
        ("Tas Kebabı", "kebap"),
        ("Kabak Dolması", "biber_dolmasi"),
        ("Lahana Sarması", "yaprak_sarma"),
        ("Bulgur Pilavı", "pirinc_pilavi"),
        ("Mercimek Köftesi", "cig_kofte"),
        ("İस्कender Kebap".replace("स्क", "sk"), "kebap"),
        ("Peperonci Pizzası", "borek"),
    ],
)
def test_no_substring_or_unverified_subtype_matching(
    non_25_dish: str,
    mn_class: str,
):
    """Alt dizge veya doğrulanmamış alt türler kesin sınıf eşleşmesi üretmez."""
    res = match_ollama_to_25_classes(non_25_dish, mn_class)
    assert res.kind == LabelMatchKind.UNLISTED_FOOD_LABEL
    assert res.matched_class is None


# ── 2. Saf Karar Fonksiyonu (S6–S9b) ve OOD Kancası Testleri ──────────────────


def test_reconcile_s6_exact_agreement_preserves_raw_mobilenet_score():
    """S6: Tam uzlaşmada MobileNet'in ham puanı değiştirilmeden korunur."""
    mn = validate_mobilenet_output(_sample_mobilenet_raw("yaprak_sarma", confidence=0.9991))
    decision = reconcile_predictions("Yaprak Sarması", mn)

    assert decision.status == "predicted"
    assert decision.source == "hybrid"
    assert decision.confidence_measured is True
    assert decision.is_placeholder is False
    assert decision.food_name == "yaprak_sarma"
    assert decision.display_name == "Yaprak Sarma"
    assert decision.confidence == 0.9991
    assert decision.energy_score == 9.7402
    assert len(decision.top3_predictions) == 3
    assert decision.should_fetch_nutrition is True


def test_reconcile_s7_different_25_class_returns_uncertain_even_if_in_top3():
    """S7: Ollama farklı bir 25 sınıf adı (top-2 dahil) döndürdüğünde uncertain döner."""
    mn = validate_mobilenet_output(_sample_mobilenet_raw("yaprak_sarma"))
    decision = reconcile_predictions("Biber Dolması", mn)

    assert decision.status == "uncertain"
    assert decision.source == "hybrid"
    assert decision.confidence_measured is False
    assert decision.confidence == 0.0
    assert decision.food_name == "Tanımlanamadı"
    assert decision.display_name is None
    assert decision.top3_predictions == []
    assert decision.is_placeholder is True
    assert decision.should_fetch_nutrition is False


def test_reconcile_s8_generic_food_returns_uncertain():
    """S8: Genel yemek adı ('Dolma') kesin uzlaşma sayılmaz ve uncertain döner."""
    mn = validate_mobilenet_output(_sample_mobilenet_raw("yaprak_sarma"))
    decision = reconcile_predictions("Dolma", mn)

    assert decision.status == "uncertain"
    assert decision.source == "hybrid"
    assert decision.confidence_measured is False
    assert decision.top3_predictions == []
    assert decision.should_fetch_nutrition is False


def test_reconcile_ood_hook_none_below_equal_above_and_negative_logsumexp():
    """
    OOD eşiği kancası:
    - None (varsayılan S9a): sınıf dışı yemek uncertain döner.
    - energy < eşik (S9b): açık küme tahmini döner; ilgisiz MobileNet puanı ve top3 aktarılmaz.
    - energy == eşik ve energy > eşik: uncertain döner.
    - Negatif LogSumExp eşik ve skorları matematiksel olarak desteklenir.
    """
    mn_pizza = validate_mobilenet_output(
        _sample_mobilenet_raw("borek", display_name="Börek", confidence=0.7421, energy_score=5.0)
    )

    # 1) Eşik None (varsayılan kalibre edilmemiş mod -> S9a uncertain)
    d_none = reconcile_predictions(
        "Peperonci Pizzası",
        mn_pizza,
        calibration=HybridCalibrationConfig(ood_energy_threshold=None),
    )
    assert d_none.status == "uncertain"
    assert d_none.source == "hybrid"
    assert d_none.should_fetch_nutrition is False

    # 2) Eşiğin altı: energy (5.0) < threshold (5.01) -> S9b predicted
    d_below = reconcile_predictions(
        "Peperonci Pizzası",
        mn_pizza,
        calibration=HybridCalibrationConfig(ood_energy_threshold=5.01),
    )
    assert d_below.status == "predicted"
    assert d_below.source == "hybrid"
    assert d_below.confidence_measured is False
    assert d_below.confidence == 0.0
    assert d_below.food_name == "Peperonci Pizzası"
    assert d_below.display_name == "Peperonci Pizzası"
    assert d_below.energy_score == 5.0
    assert d_below.top3_predictions == []
    assert d_below.is_placeholder is False
    assert d_below.should_fetch_nutrition is True

    # 3) Eşiğe tam eşitlik: energy (5.0) == threshold (5.0) -> uncertain
    d_equal = reconcile_predictions(
        "Peperonci Pizzası",
        mn_pizza,
        calibration=HybridCalibrationConfig(ood_energy_threshold=5.0),
    )
    assert d_equal.status == "uncertain"
    assert d_equal.confidence_measured is False
    assert d_equal.top3_predictions == []
    assert d_equal.should_fetch_nutrition is False

    # 4) Eşiğin üstü: energy (5.0) > threshold (4.99) -> uncertain
    d_above = reconcile_predictions(
        "Peperonci Pizzası",
        mn_pizza,
        calibration=HybridCalibrationConfig(ood_energy_threshold=4.99),
    )
    assert d_above.status == "uncertain"
    assert d_above.should_fetch_nutrition is False

    # 5) Negatif LogSumExp değerleri (-1.5 < -1.0 -> S9b; -1.0 == -1.0 -> uncertain)
    mn_neg = validate_mobilenet_output(
        _sample_mobilenet_raw("borek", display_name="Börek", confidence=0.60, energy_score=-1.5)
    )
    d_neg_below = reconcile_predictions(
        "Mercimek Çorbası",
        mn_neg,
        calibration=HybridCalibrationConfig(ood_energy_threshold=-1.0),
    )
    assert d_neg_below.status == "predicted"
    assert d_neg_below.food_name == "Mercimek Çorbası"
    assert d_neg_below.energy_score == -1.5

    d_neg_equal = reconcile_predictions(
        "Mercimek Çorbası",
        mn_neg,
        calibration=HybridCalibrationConfig(ood_energy_threshold=-1.5),
    )
    assert d_neg_equal.status == "uncertain"


@pytest.mark.parametrize(
    "bad_threshold",
    [float("nan"), float("inf"), float("-inf"), True, False, "gecersiz"],
)
def test_invalid_ood_thresholds_rejected_in_config_and_settings(bad_threshold):
    """NaN, Infinity, boolean ve sayısal olmayan eşik değerleri reddedilir."""
    with pytest.raises(ValueError):
        HybridCalibrationConfig(ood_energy_threshold=bad_threshold)

    with pytest.raises(ValidationError):
        Settings(hybrid_ood_energy_threshold=bad_threshold)


def test_settings_defaults_and_invalid_mode_rejected():
    """Varsayılan çalışma modu hybrid, eşik None olmalı; geçersiz mod reddedilmelidir."""
    default_cfg = Settings(_env_file=None)
    assert default_cfg.food_analysis_mode == "hybrid"
    assert default_cfg.hybrid_ood_energy_threshold is None

    neg_cfg = Settings(_env_file=None, hybrid_ood_energy_threshold=-2.25)
    assert neg_cfg.hybrid_ood_energy_threshold == -2.25

    with pytest.raises(ValidationError):
        Settings(_env_file=None, food_analysis_mode="gecersiz_mod")  # type: ignore[arg-type]


# ── 3. Bozuk MobileNet Çıktısı Doğrulama Testleri ────────────────────────────


@pytest.mark.parametrize(
    "corrupted_mn",
    [
        "sozluk_degil",
        {"predicted_class": "pizza", "confidence": 0.9, "energy_score": 4.0, "top3_predictions": []},
        {**_sample_mobilenet_raw(), "confidence": 0.0},
        {**_sample_mobilenet_raw(), "confidence": 1.2},
        {**_sample_mobilenet_raw(), "confidence": float("nan")},
        {**_sample_mobilenet_raw(), "confidence": True},
        {**_sample_mobilenet_raw(), "energy_score": float("inf")},
        {**_sample_mobilenet_raw(), "energy_score": float("nan")},
        {**_sample_mobilenet_raw(), "energy_score": None},
        {**_sample_mobilenet_raw(), "top3_predictions": []},
        {
            **_sample_mobilenet_raw("yaprak_sarma"),
            "top3_predictions": [
                {
                    "rank": 1,
                    "class_name": "lahmacun",
                    "display_name": "Lahmacun",
                    "confidence": 0.8,
                }
            ],
        },
    ],
)
def test_validate_mobilenet_output_rejects_corrupted_outputs(corrupted_mn):
    """Geçersiz sınıf, aralık dışı confidence veya sonlu olmayan energy_score reddedilir."""
    with pytest.raises(InvalidModelOutputError):
        validate_mobilenet_output(corrupted_mn)


@pytest.mark.parametrize(
    "bad_main_display",
    [
        "Lahmacun",
        "yaprak_sarma",
        "",
        "   ",
        None,
        123,
    ],
)
def test_validate_mobilenet_rejects_wrong_or_missing_main_display_name(
    bad_main_display,
):
    """Ana display_name kanonik DISPLAY_NAMES[predicted_class] ile uyuşmazsa reddedilir."""
    payload = _sample_mobilenet_raw("yaprak_sarma")
    payload["display_name"] = bad_main_display

    with pytest.raises(InvalidModelOutputError, match="display_name"):
        validate_mobilenet_output(payload)


@pytest.mark.parametrize(
    ("item_index", "bad_item_display"),
    [
        (0, "Lahmacun"),
        (1, "Baklava"),
        (1, "biber_dolmasi"),
        (2, ""),
        (2, None),
    ],
)
def test_validate_mobilenet_rejects_wrong_display_name_in_top3(
    item_index: int,
    bad_item_display,
):
    """top3_predictions içindeki herhangi bir öğede sınıf koduyla çelişen display_name reddedilir."""
    payload = _sample_mobilenet_raw("yaprak_sarma")
    payload["top3_predictions"][item_index]["display_name"] = bad_item_display

    with pytest.raises(InvalidModelOutputError, match="top3 display_name"):
        validate_mobilenet_output(payload)


def test_validate_mobilenet_rejects_duplicate_classes_in_top3():
    """top3_predictions içinde tekrarlanan sınıflar reddedilir."""
    dup_rank1_rank2 = _sample_mobilenet_raw("yaprak_sarma")
    dup_rank1_rank2["top3_predictions"][1] = {
        "rank": 2,
        "class_name": "yaprak_sarma",
        "display_name": DISPLAY_NAMES["yaprak_sarma"],
        "confidence": 0.0005,
    }
    with pytest.raises(InvalidModelOutputError, match="tekrarlanan sınıf"):
        validate_mobilenet_output(dup_rank1_rank2)

    dup_rank2_rank3 = _sample_mobilenet_raw("yaprak_sarma")
    dup_rank2_rank3["top3_predictions"][2] = {
        "rank": 3,
        "class_name": "biber_dolmasi",
        "display_name": DISPLAY_NAMES["biber_dolmasi"],
        "confidence": 0.0002,
    }
    with pytest.raises(InvalidModelOutputError, match="tekrarlanan sınıf"):
        validate_mobilenet_output(dup_rank2_rank3)


@pytest.mark.parametrize(
    "bad_ranks",
    [
        [1, 3, 2],
        [2, 3, 4],
        [0, 1, 2],
        [1, 1, 3],
        [1, 2, 4],
        [True, 2, 3],
    ],
)
def test_validate_mobilenet_rejects_invalid_rank_sequence(bad_ranks: list):
    """top3_predictions rank değerleri tam olarak [1, 2, 3] sırasında değilse reddedilir."""
    payload = _sample_mobilenet_raw("yaprak_sarma")
    for idx, bad_rank in enumerate(bad_ranks):
        payload["top3_predictions"][idx]["rank"] = bad_rank

    with pytest.raises(InvalidModelOutputError, match="rank"):
        validate_mobilenet_output(payload)


@pytest.mark.parametrize("bad_len", [0, 1, 2, 4])
def test_validate_mobilenet_enforces_exact_top3_length_contract(bad_len: int):
    """25 sınıflı modelin varsayılan predict(top_k=3) çıktı uzunluğu (3 öğe) korunur."""
    base = _sample_mobilenet_raw("yaprak_sarma")
    if bad_len <= 3:
        base["top3_predictions"] = base["top3_predictions"][:bad_len]
    else:
        base["top3_predictions"].append(
            {
                "rank": 4,
                "class_name": "manti",
                "display_name": DISPLAY_NAMES["manti"],
                "confidence": 0.0001,
            }
        )

    with pytest.raises(InvalidModelOutputError, match="top3_predictions"):
        validate_mobilenet_output(base)


@pytest.mark.parametrize(
    ("main_conf", "top1_conf"),
    [
        (0.95, 0.80),
        (0.80, 0.95),
        (0.7500, 0.7510),
    ],
)
def test_validate_mobilenet_rejects_main_and_top1_confidence_mismatch(
    main_conf: float,
    top1_conf: float,
):
    """Ana confidence ile top-1 confidence çeliştiğinde çıktı reddedilir."""
    payload = _sample_mobilenet_raw("yaprak_sarma", confidence=main_conf)
    payload["top3_predictions"][0]["confidence"] = top1_conf
    payload["top3_predictions"][1]["confidence"] = 0.05
    payload["top3_predictions"][2]["confidence"] = 0.01

    with pytest.raises(InvalidModelOutputError):
        validate_mobilenet_output(payload)


@pytest.mark.parametrize(
    ("main_conf", "scores"),
    [
        (0.70, [0.70, 0.10, 0.20]),
        (0.45, [0.45, 0.50, 0.05]),
        (0.60, [0.60, 0.2000, 0.2005]),
    ],
)
def test_validate_mobilenet_rejects_unsorted_top3_scores(
    main_conf: float,
    scores: list[float],
):
    """top3_predictions güven puanları büyükten küçüğe sıralı değilse reddedilir."""
    payload = _sample_mobilenet_raw("yaprak_sarma", confidence=main_conf)
    for idx, sc in enumerate(scores):
        payload["top3_predictions"][idx]["confidence"] = sc

    with pytest.raises(InvalidModelOutputError, match="sıralı değil"):
        validate_mobilenet_output(payload)


def test_validate_mobilenet_preserves_valid_realistic_outputs_and_rounded_ties():
    """
    Gerçek FoodClassifierService.predict() çıktısı (9 anahtar, 4 ondalık yuvarlama,
    eşit yuvarlanmış kuyruk puanları [1.0, 0.0, 0.0] / [0.9990, 0.0005, 0.0005],
    25 sınıfın tamamı ve NFD Unicode Türkçe karakterler) yanlışlıkla reddedilmez.
    """
    # 1) Tüm 25 sınıf için geçerli standart çıktı kabul edilmelidir
    for cls_code in EXPECTED_25_CLASSES:
        validated = validate_mobilenet_output(_sample_mobilenet_raw(cls_code))
        assert validated.predicted_class == cls_code
        assert validated.display_name == DISPLAY_NAMES[cls_code]
        assert len(validated.top3_predictions) == 3

    # 2) Gerçek FoodClassifierService.predict() sözlük yapısı ve yuvarlanmış eşit kuyruk puanları
    realistic_predict_dict = {
        "predicted_class": "icli_kofte",
        "display_name": unicodedata.normalize("NFD", "İçli Köfte"),
        "confidence": 1.0,
        "energy_score": 12.4831,
        "top3_predictions": [
            {
                "rank": 1,
                "class_name": "icli_kofte",
                "display_name": "İçli Köfte",
                "confidence": 1.0,
            },
            {
                "rank": 2,
                "class_name": "cig_kofte",
                "display_name": "Çiğ Köfte",
                "confidence": 0.0,
            },
            {
                "rank": 3,
                "class_name": "izmir_kofte",
                "display_name": "İzmir Köfte",
                "confidence": 0.0,
            },
        ],
        "all_raw_softmax": {
            c: (1.0 if c == "icli_kofte" else 0.0) for c in EXPECTED_25_CLASSES
        },
        "is_calibrated": False,
        "device_used": "cuda:0",
        "message": "Yemek tahmini yerel MobileNetV3-Small (25 Sınıf) modeli tarafından üretilmiştir.",
    }
    validated_real = validate_mobilenet_output(realistic_predict_dict)
    assert validated_real.predicted_class == "icli_kofte"
    assert validated_real.display_name == "İçli Köfte"
    assert validated_real.confidence == 1.0
    assert [p.confidence for p in validated_real.top3_predictions] == [1.0, 0.0, 0.0]

    # 3) Kayan nokta yuvarlama toleransı: 0.87654 (ham) vs 0.8765 (round(..., 4)) ve eşit 2./3. sıra
    rounded_tie_dict = _sample_mobilenet_raw("manti", confidence=0.87654)
    rounded_tie_dict["top3_predictions"][0]["confidence"] = 0.8765
    rounded_tie_dict["top3_predictions"][1]["confidence"] = 0.0617
    rounded_tie_dict["top3_predictions"][2]["confidence"] = 0.0617
    validated_tie = validate_mobilenet_output(rounded_tie_dict)
    assert validated_tie.predicted_class == "manti"
    assert validated_tie.display_name == "Mantı"


# ── 4. Sıralı Orkestrasyon (S1–S6) ve Çağrı Sayısı Testleri ──────────────────


@pytest.mark.parametrize(
    ("ollama_status", "expected_source"),
    [
        ("not_food", "ollama"),
        ("uncertain", "ollama"),
        ("error", None),
    ],
)
def test_hybrid_skips_mobilenet_and_nutrition_when_ollama_not_predicted(
    ollama_status: str,
    expected_source: str | None,
):
    """S1/S2/S3: Ollama not_food, uncertain veya error döndürdüğünde MobileNet 0 kez çağrılır."""
    events: list[str] = []

    class _SpyClassifier:
        def predict(self, data: bytes) -> dict:
            events.append("mobilenet")
            return _sample_mobilenet_raw("lokum", confidence=0.95, energy_score=8.0)

    async def fake_recognize(data: bytes) -> dict:
        events.append("ollama")
        return {
            "status": ollama_status,
            "food_name": "Tanımlanamadı",
            "confidence": 0.0,
            "is_placeholder": True,
            "message": f"Durum: {ollama_status}",
        }

    def spy_nutrition(food_name: str) -> dict:
        events.append("nutrition")
        return {}

    resp = asyncio.run(
        analyze_food_hybrid(
            b"fake_jpeg",
            _SpyClassifier(),
            recognize_fn=fake_recognize,
            nutrition_fn=spy_nutrition,
        )
    )

    assert events == ["ollama"]
    assert resp.status == ollama_status
    assert resp.source == expected_source
    assert resp.confidence_measured is False
    assert resp.is_placeholder is True
    assert resp.top3_predictions == []


def test_hybrid_sequential_order_on_agreement_and_s4_s5_distinction():
    """
    - S6'da sıralı çağrı düzeni ['ollama', 'mobilenet', 'nutrition'] olmalıdır.
    - S4'te (classifier=None) tekil Ollama fallback çalışır.
    - S5'te (MobileNet çalışma zamanı hatası / bozuk çıktı) status='error', source=None döner
      ve dahili dosya yolu sızmaz.
    """
    events: list[str] = []

    class _OrderedClassifier:
        def predict(self, data: bytes) -> dict:
            events.append("mobilenet")
            return _sample_mobilenet_raw("lahmacun", display_name="Lahmacun", confidence=0.92)

    async def fake_recognize_lahmacun(data: bytes) -> dict:
        events.append("ollama")
        return {
            "status": "predicted",
            "food_name": "Lahmacun",
            "confidence": 0.0,
            "is_placeholder": False,
            "message": "Ollama tahmini.",
        }

    def spy_nutrition(food_name: str) -> dict:
        events.append(f"nutrition:{food_name}")
        return {
            "calories": None,
            "protein": None,
            "carbs": None,
            "fat": None,
            "fiber": None,
        }

    # S6 sıralı çalışma kontrolü
    resp_s6 = asyncio.run(
        analyze_food_hybrid(
            b"jpeg",
            _OrderedClassifier(),
            recognize_fn=fake_recognize_lahmacun,
            nutrition_fn=spy_nutrition,
        )
    )
    assert events == ["ollama", "mobilenet", "nutrition:lahmacun"]
    assert resp_s6.status == "predicted"
    assert resp_s6.source == "hybrid"
    assert resp_s6.confidence_measured is True
    assert resp_s6.confidence == 0.92

    # S4: classifier=None -> tekil Ollama fallback
    events.clear()
    resp_s4 = asyncio.run(
        analyze_food_hybrid(
            b"jpeg",
            None,
            recognize_fn=fake_recognize_lahmacun,
            nutrition_fn=spy_nutrition,
        )
    )
    assert events == ["ollama", "nutrition:Lahmacun"]
    assert resp_s4.status == "predicted"
    assert resp_s4.source == "ollama"
    assert resp_s4.confidence_measured is False

    # S5: MobileNet çalışma zamanı hatası -> status='error', dahili dosya yolu sızmaz
    events.clear()

    class _FailingClassifier:
        def predict(self, data: bytes) -> dict:
            events.append("mobilenet_fail")
            raise FoodClassifierError(r"C:\secret\internal\mobilenet.pt bozuk")

    resp_s5 = asyncio.run(
        analyze_food_hybrid(
            b"jpeg",
            _FailingClassifier(),
            recognize_fn=fake_recognize_lahmacun,
            nutrition_fn=spy_nutrition,
        )
    )
    assert events == ["ollama", "mobilenet_fail"]
    assert resp_s5.status == "error"
    assert resp_s5.source is None
    assert resp_s5.is_placeholder is True
    assert r"C:\secret" not in resp_s5.message
    assert "mobilenet.pt" not in resp_s5.message


def test_ollama_only_never_touches_mobilenet():
    """ollama_only yardımcı akışı yalnızca 1 kez Ollama ve predicted ise 1 kez besin servisi çağırır."""
    calls: list[str] = []

    async def fake_recognize(data: bytes) -> dict:
        calls.append("ollama")
        return {
            "status": "predicted",
            "food_name": "  Menemen  ",
            "confidence": 0.0,
            "is_placeholder": False,
            "message": "Test",
        }

    def spy_nutrition(name: str) -> dict:
        calls.append(f"nutrition:{name}")
        return {
            "calories": None,
            "protein": None,
            "carbs": None,
            "fat": None,
            "fiber": None,
        }

    resp = asyncio.run(
        analyze_food_ollama_only(
            b"jpeg",
            recognize_fn=fake_recognize,
            nutrition_fn=spy_nutrition,
        )
    )
    assert calls == ["ollama", "nutrition:Menemen"]
    assert resp.status == "predicted"
    assert resp.source == "ollama"
    assert resp.display_name == "Menemen"


@pytest.mark.parametrize(
    ("sensitive_msg", "forbidden_fragment"),
    [
        (
            r"Model yüklenemedi: C:\Users\Admin\NutriAI\ml\models\mobilenetv3_small_25class.pt",
            "mobilenetv3_small_25class.pt",
        ),
        (
            'Traceback (most recent call last):\n  File "/app/services/food_recognition.py", line 96',
            "Traceback",
        ),
        (
            "ConnectError: http://127.0.0.1:11434/api/generate [WinError 10061] bağlantı reddedildi",
            "127.0.0.1",
        ),
        (
            "Ollama HTTP hatası: 500 — qwen2.5vl:7b CUDA out of memory",
            "qwen2.5vl",
        ),
        (
            "Authorization: Bearer gizli_token_999 doğrulaması başarısız",
            "gizli_token_999",
        ),
    ],
)
def test_sensitive_service_error_messages_never_leak_to_api_response(
    caplog,
    sensitive_msg: str,
    forbidden_fragment: str,
):
    """
    Sahte servis hata mesajlarındaki dahili dosya yolları, traceback, port/URL ve
    hassas teknik bilgiler API yanıtına sızmaz; sunucu loglarında uyarı olarak kalır.
    """

    async def fake_error_recognize(data: bytes) -> dict:
        return {
            "status": "error",
            "food_name": "Tanımlanamadı",
            "confidence": 0.0,
            "is_placeholder": True,
            "message": sensitive_msg,
        }

    with caplog.at_level("WARNING"):
        resp = asyncio.run(
            analyze_food_hybrid(
                b"jpeg",
                None,
                recognize_fn=fake_error_recognize,
                nutrition_fn=lambda _: {},
            )
        )

    assert resp.status == "error"
    assert resp.source is None
    assert resp.is_placeholder is True
    assert forbidden_fragment not in resp.message
    assert "C:\\" not in resp.message
    assert "http://" not in resp.message
    assert "11434" not in resp.message
    assert any(forbidden_fragment in rec.getMessage() for rec in caplog.records)


def test_contradictory_mobilenet_display_name_is_blocked_in_hybrid_flow():
    """Hibrit akışta çelişkili MobileNet display_name S5 ile engellenir ve kullanıcıya ulaşmaz."""

    class _ContradictoryClassifier:
        def predict(self, data: bytes) -> dict:
            bad = _sample_mobilenet_raw("yaprak_sarma")
            bad["display_name"] = "Lahmacun"
            return bad

    async def fake_recognize(data: bytes) -> dict:
        return {
            "status": "predicted",
            "food_name": "Yaprak Sarması",
            "confidence": 0.0,
            "is_placeholder": False,
            "message": "Ollama tahmini.",
        }

    resp = asyncio.run(
        analyze_food_hybrid(
            b"jpeg",
            _ContradictoryClassifier(),
            recognize_fn=fake_recognize,
            nutrition_fn=lambda _: {},
        )
    )
    assert resp.status == "error"
    assert resp.source is None
    assert resp.display_name is None
    assert resp.food_name == "Tanımlanamadı"
    assert "Lahmacun" not in resp.message
