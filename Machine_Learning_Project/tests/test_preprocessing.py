"""Tests for the numerical and text parsing/cleaning code."""

import numpy as np
import pandas as pd
import pytest

from numerical.improvements import drop_raw_name
from numerical.preprocessing import parse_number, prepare_features, torque_to_features
from text.improvements import clean_text_keep_negations
from text.preprocessing import clean_text


def _raw_car_row():
    return {
        "name": "Maruti Swift Dzire VDI", "year": 2014, "km_driven": 145500,
        "fuel": "Diesel", "seller_type": "Individual", "transmission": "Manual",
        "owner": "First Owner", "mileage": "23.4 kmpl", "engine": "1248 CC",
        "max_power": "74 bhp", "torque": "190Nm@ 2000rpm", "seats": 5,
    }


def test_parse_number():
    assert parse_number("23.4 kmpl") == 23.4
    assert parse_number("1248 CC") == 1248.0
    assert np.isnan(parse_number(None))


def test_torque_to_features():
    nm, rpm = torque_to_features("190Nm@ 2000rpm")
    assert nm == pytest.approx(190.0)
    assert rpm == pytest.approx(2000.0)

    kgm, rpm2 = torque_to_features("14.5 kgm@ 4000 rpm")
    assert kgm == pytest.approx(14.5 * 9.80665)
    assert rpm2 == pytest.approx(4000.0)

    nm3, rpm3 = torque_to_features(None)
    assert np.isnan(nm3) and np.isnan(rpm3)


def test_prepare_features_and_explicit_deduplication():
    raw = pd.DataFrame([_raw_car_row()])
    features = prepare_features(raw)
    for column in ("brand", "mileage_unit", "torque_nm", "torque_rpm"):
        assert column in features.columns
    assert features.loc[0, "brand"] == "Maruti"
    assert features.loc[0, "mileage"] == 23.4
    assert "name" in features.columns
    assert "name" not in drop_raw_name(features).columns

    doubled = pd.concat([raw, raw], ignore_index=True)
    assert len(prepare_features(doubled, drop_duplicates=False)) == 2
    assert len(prepare_features(doubled)) == 1


def test_clean_text_removes_markup_and_numbers():
    cleaned = clean_text("<b>FREE</b> money!!! 123 win now")
    assert "<b>" not in cleaned
    assert "!" not in cleaned
    assert "123" not in cleaned
    assert "free" in cleaned


def test_negation_words_can_be_kept():
    assert "not" not in clean_text("this is not a scam")
    assert "not" in clean_text_keep_negations("this is not a scam")
