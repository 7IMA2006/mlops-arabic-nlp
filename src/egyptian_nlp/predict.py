from __future__ import annotations

import joblib

from . import config

_MODEL = None


def load_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = joblib.load(config.MODEL_DIR / "model.joblib")
    return _MODEL


def predict(text: str) -> dict:
    model = load_model()
    proba = model.predict_proba([text])[0]
    labels = list(model.classes_)
    best = int(proba.argmax())
    return {
        "label": labels[best],
        "confidence": round(float(proba[best]), 4),
        "probabilities": {labels[i]: round(float(p), 4) for i, p in enumerate(proba)},
    }
