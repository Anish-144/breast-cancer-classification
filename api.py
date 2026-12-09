"""
api.py  (OPTIONAL BONUS)
========================
A minimal FastAPI service exposing the trained pipeline.

Endpoints
---------
  GET  /health   -> {"status": "ok", "model_loaded": true, ...}
  POST /predict  -> body {"features": [30 numbers]}
                    returns {"predicted_class", "label",
                             "probabilities": {"malignant", "benign"}}

The validation rules are the SAME ones predict.py uses (`validate_features`),
so the API and the CLI behave identically. Invalid input returns HTTP 422 with
a clear message instead of a traceback. The model is loaded ONCE at startup.

Run it with:
    uvicorn api:app --reload
Then open the interactive docs at http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import bc_utils as U

# A place to hold the model so it is loaded exactly once, at startup.
_state = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- startup: load the model once ------------------------------------
    if U.MODEL_PATH.exists():
        _state["model"] = joblib.load(U.MODEL_PATH)
    else:
        _state["model"] = None  # /health will report it; /predict will 503
    yield
    # --- shutdown: nothing to clean up -----------------------------------
    _state["model"] = None


app = FastAPI(
    title="Breast Cancer Classifier API",
    description="Educational model only -- NOT a clinical diagnosis tool.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    """Request body: exactly 30 ordered numerical features.

    `features` is deliberately an untyped list (not List[float]) so that EVERY
    validation decision -- count, missing, non-numeric, NaN/inf -- is made by
    bc_utils.validate_features, exactly as the CLI does. That keeps the API and
    the CLI error messages identical instead of letting pydantic reject some
    inputs with a different format before our code runs.
    """
    features: list = Field(
        ...,
        description=f"Exactly {U.N_FEATURES} numerical features, in order starting "
                    f"with '{U.FEATURE_NAMES[0]}'.",
    )


class Probabilities(BaseModel):
    malignant: float
    benign: float


class PredictResponse(BaseModel):
    predicted_class: int
    label: str
    probabilities: Probabilities
    disclaimer: str = U.DISCLAIMER


@app.get("/health")
def health():
    """Liveness/readiness check."""
    return {
        "status": "ok",
        "model_loaded": _state["model"] is not None,
        "n_features_expected": U.N_FEATURES,
        "class_map": {str(k): v for k, v in U.CLASS_MAP.items()},
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """Classify one sample. Reuses bc_utils.validate_features for validation."""
    model = _state["model"]
    if model is None:
        # Model missing -> 503 Service Unavailable, with instructions.
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded. Run `python train.py` to create "
                   f"{U.MODEL_PATH.name} first.",
        )

    # Validate with the SAME rules as the CLI. Invalid input -> HTTP 422.
    try:
        features = U.validate_features(request.features)
    except U.FeatureValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    # Build a DataFrame with proper feature names (no sklearn warning).
    X = pd.DataFrame([features], columns=U.FEATURE_NAMES)
    predicted_class = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]

    return PredictResponse(
        predicted_class=predicted_class,
        label=U.CLASS_MAP[predicted_class],
        probabilities=Probabilities(
            malignant=round(float(proba[U.MALIGNANT]), 4),
            benign=round(float(proba[U.BENIGN]), 4),
        ),
    )
