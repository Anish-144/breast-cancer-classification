"""
predict.py
==========
Command-line inference for the breast-cancer classifier.

It loads the serialized pipeline (`models/model.joblib`) and prints, as JSON,
the predicted class (0/1), the human label (malignant/benign) and the
probability of BOTH classes.

Usage
-----
  # 30 values as positional arguments (comma, space or newline separated):
  python predict.py 17.99 10.38 122.8 ... 0.1189

  # or from a file (comma, space or newline separated):
  python predict.py --file examples/example_input_malignant.txt

Behaviour
---------
* Exactly 30 ordered numerical features are required (the order printed by
  `--help`/on error). Validation lives in `bc_utils.validate_features`, so the
  optional API reuses the exact same rules.
* Invalid input -> a clear message on stderr and a non-zero exit code. The tool
  never crashes with a traceback for bad user input.
* If the model file is missing, it says so and tells you to run train.py first.
* The input is built as a DataFrame with the correct feature names, so
  scikit-learn does not emit a "feature names" warning.
"""

from __future__ import annotations

import argparse
import json
import sys

import bc_utils as U


def _eprint(msg: str) -> None:
    """Print an error message to stderr."""
    print(msg, file=sys.stderr)


def read_values_from_file(path: str) -> list:
    """Read raw tokens from a file (comma, space or newline separated).

    If the file contains commas it is treated as comma-delimited and EMPTY
    fields are preserved (so `a,,b` is reported as a missing value at its
    position, not silently dropped). Otherwise the file is split on whitespace.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except FileNotFoundError:
        raise U.FeatureValidationError(f"Input file not found: {path}")
    except OSError as exc:
        raise U.FeatureValidationError(f"Could not read input file {path}: {exc}")
    if "," in text:
        # Comma-delimited: keep empty fields so missing values are caught by
        # position. Strip surrounding whitespace/newlines from each field.
        tokens = [t.strip() for t in text.strip().split(",")]
    else:
        # Space- or newline-separated: ordinary whitespace split.
        tokens = text.split()
    return tokens


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Classify a breast-tissue sample as malignant (0) or benign (1). "
                    "Provide exactly 30 numerical features in order.",
        epilog="Example: python predict.py --file examples/example_input_malignant.txt",
    )
    parser.add_argument(
        "values",
        nargs="*",
        help="The 30 feature values as positional args (comma/space separated).",
    )
    parser.add_argument(
        "--file",
        "-f",
        dest="file",
        default=None,
        help="Read the 30 values from a file (comma, space or newline separated).",
    )
    parser.add_argument(
        "--threshold",
        "-t",
        dest="threshold",
        type=float,
        default=None,
        help="Operating threshold on P(malignant) in [0, 1]. Predict malignant when "
             "P(malignant) >= threshold. Default: the 'operating_threshold' in "
             "model_metadata.json (0.50 as shipped). Lower it to catch more malignant "
             "cases at the cost of more benign false alarms.",
    )
    return parser.parse_args(argv)


def load_model():
    """Load the serialized pipeline, with a friendly message if it is missing."""
    if not U.MODEL_PATH.exists():
        _eprint(
            f"Model file not found at {U.MODEL_PATH}.\n"
            f"Please run `python train.py` first to train and save the model."
        )
        sys.exit(2)
    try:
        import joblib

        return joblib.load(U.MODEL_PATH)
    except Exception as exc:  # pragma: no cover - defensive
        _eprint(f"Failed to load the model from {U.MODEL_PATH}: {exc}")
        sys.exit(2)


def resolve_threshold(cli_threshold):
    """Resolve the operating threshold: CLI flag > metadata > 0.50 default.

    Returns (threshold, source). `threshold` is None if the value is out of the
    [0, 1] range, so the caller can report a clean error. Keeping the policy here
    means the model's shipped default (metadata) and an interactive override
    (--threshold) are decided in one place.
    """
    if cli_threshold is not None:
        t, source = float(cli_threshold), "command-line --threshold"
    else:
        t, source = 0.5, "default (0.50)"
        try:
            meta = json.loads(U.METADATA_PATH.read_text(encoding="utf-8"))
            if "operating_threshold" in meta and meta["operating_threshold"] is not None:
                t = float(meta["operating_threshold"])
                source = "model_metadata.json (operating_threshold)"
        except Exception:
            pass  # metadata is optional; fall back to the 0.50 default
    if not (0.0 <= t <= 1.0):
        return None, source
    return t, source


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    # --- Gather the raw values (file takes precedence if given) ----------
    try:
        if args.file is not None:
            raw_values = read_values_from_file(args.file)
        else:
            raw_values = args.values
        if not raw_values:
            _eprint(
                "No input provided. Pass 30 values as arguments or use --file.\n"
                "Example: python predict.py --file examples/example_input_malignant.txt"
            )
            return 1

        # --- Validate & parse (count, missing, non-numeric, inf) ---------
        features = U.validate_features(raw_values)
    except U.FeatureValidationError as exc:
        _eprint(f"Input error: {exc}")
        return 1

    # --- Resolve the operating threshold ---------------------------------
    threshold, threshold_source = resolve_threshold(args.threshold)
    if threshold is None:
        _eprint(
            f"Input error: --threshold must be a number in [0, 1], got "
            f"{args.threshold!r}."
        )
        return 1

    # --- Load the model and predict --------------------------------------
    model = load_model()
    # Build a one-row DataFrame with the correct column names (no sklearn warning).
    import pandas as pd

    X = pd.DataFrame([features], columns=U.FEATURE_NAMES)

    try:
        proba = model.predict_proba(X)[0]
    except Exception as exc:  # pragma: no cover - defensive
        _eprint(f"Prediction failed unexpectedly: {exc}")
        return 2

    # Apply the operating threshold on P(malignant). At the default 0.50 this
    # reproduces the model's own predict(); a lower threshold trades benign false
    # alarms for higher malignant recall (see the README trade-off analysis).
    p_malignant = float(proba[U.MALIGNANT])
    predicted_class = U.MALIGNANT if p_malignant >= threshold else U.BENIGN

    result = {
        "predicted_class": predicted_class,
        "label": U.CLASS_MAP[predicted_class],
        "probabilities": {
            "malignant": round(float(proba[U.MALIGNANT]), 4),
            "benign": round(float(proba[U.BENIGN]), 4),
        },
        "threshold_used": round(threshold, 4),
        "threshold_source": threshold_source,
        "disclaimer": U.DISCLAIMER,
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
