"""Unit tests for input validation and the inference round-trip.

Run from the project root:

    pytest -q

These tests pin the contract that both `predict.py` and `api.py` rely on
(`bc_utils.validate_features`): exactly 30 ordered numbers, with clear errors for
the wrong count, missing values, non-numeric values, NaN/inf and booleans. The
last test loads the serialized pipeline and checks a known malignant row, so a
broken model or a changed feature order is caught too.
"""

import pytest

import bc_utils as U

# A valid 30-feature row: a real malignant sample (dataset index 0).
VALID_ROW = [
    17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
    1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
    25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189,
]


def test_feature_order_has_exactly_30_names():
    assert U.N_FEATURES == 30
    assert len(U.FEATURE_NAMES) == 30
    assert len(VALID_ROW) == 30


def test_valid_row_passes_and_returns_floats():
    out = U.validate_features(VALID_ROW)
    assert len(out) == 30
    assert all(isinstance(v, float) for v in out)


def test_valid_row_from_strings_passes():
    out = U.validate_features([str(v) for v in VALID_ROW])
    assert len(out) == 30
    assert out[0] == pytest.approx(17.99)


@pytest.mark.parametrize("n", [0, 1, 29, 31, 60])
def test_wrong_count_raises(n):
    with pytest.raises(U.FeatureValidationError):
        U.validate_features([1.0] * n)


@pytest.mark.parametrize("bad", ["", "nan", "none", "null", "na", "n/a", "?", None])
def test_missing_value_raises(bad):
    row = list(VALID_ROW)
    row[2] = bad
    with pytest.raises(U.FeatureValidationError):
        U.validate_features(row)


@pytest.mark.parametrize("bad", ["abc", "true", "12.3.4", "1,2"])
def test_non_numeric_raises(bad):
    row = list(VALID_ROW)
    row[2] = bad
    with pytest.raises(U.FeatureValidationError):
        U.validate_features(row)


def test_nan_float_raises():
    row = list(VALID_ROW)
    row[5] = float("nan")
    with pytest.raises(U.FeatureValidationError):
        U.validate_features(row)


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), "inf", "-inf"])
def test_infinity_raises(bad):
    row = list(VALID_ROW)
    row[5] = bad
    with pytest.raises(U.FeatureValidationError):
        U.validate_features(row)


def test_boolean_is_rejected():
    # bool is a subclass of int, so float(True) == 1.0 would otherwise slip through.
    row = list(VALID_ROW)
    row[0] = True
    with pytest.raises(U.FeatureValidationError):
        U.validate_features(row)


def test_error_message_names_position_and_feature():
    row = list(VALID_ROW)
    row[2] = "abc"
    with pytest.raises(U.FeatureValidationError) as exc_info:
        U.validate_features(row)
    msg = str(exc_info.value)
    assert "position 3" in msg
    assert "mean perimeter" in msg


@pytest.mark.skipif(
    not U.MODEL_PATH.exists(), reason="run `python train.py` first to create model.joblib"
)
def test_model_roundtrip_on_known_malignant_row():
    import joblib
    import pandas as pd

    model = joblib.load(U.MODEL_PATH)
    X = pd.DataFrame([U.validate_features(VALID_ROW)], columns=U.FEATURE_NAMES)
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]

    assert pred in (U.MALIGNANT, U.BENIGN)
    # Probabilities are a valid distribution over the two classes.
    assert proba[U.MALIGNANT] == pytest.approx(1.0 - proba[U.BENIGN], abs=1e-6)
    # This is a textbook malignant case; the model should call it malignant.
    assert pred == U.MALIGNANT
