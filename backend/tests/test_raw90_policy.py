"""Boundary checks for the frozen raw_90 production policy."""

import pytest

from app.services.hybrid_food_analyzer import (
    HybridCalibrationConfig, ValidatedMobileNetOutput, reconcile_predictions,
)
from app.services.raw90_rules import ENERGY_THRESHOLD, MIN_RAW_MSP


@pytest.mark.parametrize(("name", "confidence", "energy", "status", "branch", "label"), [
    ("Stuffed Grape Leaves", 0.2, 0.0, "predicted", "agreement", "yaprak_sarma"),
    ("YAPRAK_DOLMASI", 0.5, 7.0, "predicted", "agreement", "yaprak_sarma"),
    ("Biber Dolması", 0.99, 9.0, "uncertain", "disagreement", None),
    ("Dolma", 0.99, 9.0, "uncertain", "ambiguous", None),
    ("Food", 0.99, 9.0, "uncertain", "generic", None),
    ("Simit and Baklava", 0.99, 9.0, "uncertain", "multiple", None),
    ("unknown", 0.99, 9.0, "error", "invalid_label", None),
    ("Pepperoni Pizza", 0.99, 4.6395, "predicted", "outside_below_energy", "Pepperoni Pizza"),
    ("Pepperoni Pizza", 0.99, ENERGY_THRESHOLD, "uncertain", "outside", None),
    ("Pepperoni Pizza", 0.99, 4.6396, "uncertain", "outside", None),
    ("Çözümlenemeyen yemek adı", 0.8999, ENERGY_THRESHOLD, "uncertain", "unmapped", None),
    ("Çözümlenemeyen yemek adı", MIN_RAW_MSP, 4.6395, "uncertain", "unmapped", None),
    ("Çözümlenemeyen yemek adı", MIN_RAW_MSP, ENERGY_THRESHOLD, "predicted",
     "mobile_supported_by_scores", "yaprak_sarma"),
    ("Çözümlenemeyen yemek adı", 0.9001, 4.6396, "predicted", "mobile_supported_by_scores", "yaprak_sarma"),
])
def test_frozen_raw90_decision_boundaries(name, confidence, energy, status, branch, label):
    mobile = ValidatedMobileNetOutput("yaprak_sarma", "Yaprak Sarma", confidence, energy)
    result = reconcile_predictions(name, mobile, HybridCalibrationConfig(policy="raw_90"))
    assert result.status == status
    assert result.branch == branch
    assert result.should_fetch_nutrition == (status == "predicted")
    if label is not None:
        assert result.food_name == label
        assert result.source == "hybrid"
        assert result.confidence_measured == (branch != "outside_below_energy")
        assert result.confidence == (confidence if result.confidence_measured else 0)
    elif status == "error":
        assert result.source is None


def test_raw90_cannot_be_overridden_by_legacy_threshold():
    with pytest.raises(ValueError):
        HybridCalibrationConfig(ood_energy_threshold=1.0, policy="raw_90")
