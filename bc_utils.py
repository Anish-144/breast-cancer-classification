"""
bc_utils.py
===========
Shared constants and helpers for the breast-cancer classification project.

Everything that both `train.py`, `predict.py` and `api.py` need to agree on lives
here, in ONE place, so the three scripts can never drift apart:

* the 30 feature names, in the exact order the model expects them;
* the class encoding (0 = malignant, 1 = benign) -- we keep scikit-learn's
  native encoding and never flip it;
* the project paths;
* the cost assumption used for model selection (a missed cancer is treated as
  10x worse than a false alarm);
* `validate_features()`, the single input-validation routine reused by both the
  command-line tool and the optional API, so they behave identically.

The module imports nothing heavy (only the standard library), so importing it is
cheap and cannot fail because of a missing ML dependency.
"""

from __future__ import annotations

import math
from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# A single seed is reused by every model and every splitter that accepts one.
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Class encoding  (scikit-learn's native encoding -- do NOT flip it)
# ---------------------------------------------------------------------------
MALIGNANT = 0
BENIGN = 1
CLASS_MAP = {MALIGNANT: "malignant", BENIGN: "benign"}
# target_names[i] is the label for class i, handy for classification_report etc.
TARGET_NAMES = [CLASS_MAP[0], CLASS_MAP[1]]  # ["malignant", "benign"]

# ---------------------------------------------------------------------------
# Cost assumption (documented, explicit)
# ---------------------------------------------------------------------------
# A false negative (a malignant tumour predicted benign) is a missed cancer and
# is treated as 10x worse than a false positive (a benign case flagged as
# malignant, i.e. a false alarm). These numbers are an assumption we chose for
# this exercise; a clinician would set them in practice.
FN_COST = 10  # cost of malignant predicted benign  (dangerous miss)
FP_COST = 1   # cost of benign predicted malignant   (false alarm)

# ---------------------------------------------------------------------------
# Feature names, in the exact order returned by load_breast_cancer().
# ---------------------------------------------------------------------------
# These are hard-coded so that predict.py / api.py never need to load the
# dataset just to know the feature order. train.py asserts that this list still
# matches sklearn's `feature_names`, which would catch any future drift.
FEATURE_NAMES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
]
N_FEATURES = len(FEATURE_NAMES)  # 30

# ---------------------------------------------------------------------------
# Project paths (resolved relative to THIS file, so scripts work from anywhere)
# ---------------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
MODELS_DIR = PACKAGE_DIR / "models"
OUTPUTS_DIR = PACKAGE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
EXAMPLES_DIR = PACKAGE_DIR / "examples"

MODEL_PATH = MODELS_DIR / "model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Tokens that we treat as "missing" when they arrive as strings (CLI / file).
_MISSING_TOKENS = {"", "nan", "none", "null", "na", "n/a", "?"}


class FeatureValidationError(ValueError):
    """Raised when the 30 input features are malformed.

    Subclasses ValueError so generic callers still catch it, but having a
    dedicated type lets predict.py / api.py distinguish *bad user input*
    (return a clean error) from an *unexpected bug* (a real traceback).
    """


def validate_features(raw_values):
    """Validate and parse a sequence of 30 raw feature values.

    `raw_values` may contain strings (from the CLI or a file) or numbers
    (from a JSON body). The function returns a list of exactly 30 Python
    floats in feature order, or raises `FeatureValidationError` with a clear,
    position-aware message. It never lets a bad input crash with a traceback.

    Checks, in order:
      1. the count is exactly 30 (names the expected and received counts);
      2. no missing values -- None, empty, NaN, "nan"/"none"/"null"/"na";
      3. no non-numeric values -- e.g. "abc", "true";
      4. no infinities (inf / -inf).
    Errors 2-4 name the 1-based position and the feature name.
    """
    values = list(raw_values)

    # --- 1. Feature count -------------------------------------------------
    n = len(values)
    if n != N_FEATURES:
        raise FeatureValidationError(
            f"Incorrect feature count: expected exactly {N_FEATURES} values, "
            f"but received {n}. Provide the 30 features in order, starting with "
            f"'{FEATURE_NAMES[0]}' and ending with '{FEATURE_NAMES[-1]}'."
        )

    cleaned = []
    for i, value in enumerate(values):
        pos = i + 1  # human-friendly 1-based position
        name = FEATURE_NAMES[i]

        # --- 2a. Missing: Python None ------------------------------------
        if value is None:
            raise FeatureValidationError(
                f"Missing value at position {pos} (feature '{name}'): "
                f"the value is empty/None."
            )

        # --- 3a. Reject booleans explicitly ------------------------------
        # In Python bool is a subclass of int, so float(True) == 1.0 would
        # otherwise sneak through. A measurement is never a boolean.
        if isinstance(value, bool):
            raise FeatureValidationError(
                f"Non-numeric value at position {pos} (feature '{name}'): "
                f"got the boolean {value!r}, expected a number."
            )

        # --- String inputs: check missing tokens, then parse -------------
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.lower() in _MISSING_TOKENS:
                raise FeatureValidationError(
                    f"Missing value at position {pos} (feature '{name}'): "
                    f"got {value!r}."
                )
            try:
                number = float(stripped)
            except (ValueError, TypeError):
                raise FeatureValidationError(
                    f"Non-numeric value at position {pos} (feature '{name}'): "
                    f"cannot interpret {value!r} as a number."
                )
        else:
            # --- Numeric (or anything else) inputs -----------------------
            try:
                number = float(value)
            except (ValueError, TypeError):
                raise FeatureValidationError(
                    f"Non-numeric value at position {pos} (feature '{name}'): "
                    f"cannot interpret {value!r} as a number."
                )

        # --- 2b. Missing: NaN (covers float('nan') and "nan") ------------
        if math.isnan(number):
            raise FeatureValidationError(
                f"Missing value at position {pos} (feature '{name}'): "
                f"the value is NaN."
            )

        # --- 4. Reject infinities ----------------------------------------
        if math.isinf(number):
            raise FeatureValidationError(
                f"Invalid value at position {pos} (feature '{name}'): "
                f"the value is infinite ({value!r}); a real measurement is finite."
            )

        cleaned.append(number)

    return cleaned


# A one-line, reusable disclaimer so every entry point says the same thing.
DISCLAIMER = (
    "Educational model only -- NOT a clinical diagnosis. "
    "Do not use for real medical decisions."
)
