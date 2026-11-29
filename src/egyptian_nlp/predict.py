from __future__ import annotations

import hashlib
import io
import math
import threading
import joblib
from . import config
from .data import normalize_key

_MODEL = None
_MODEL_SHA256 = None
_LOAD_LOCK = threading.Lock()


class ModelUnavailable(RuntimeError):
    pass


class InvalidText(ValueError):
    pass


def validate_model(model):
    """Serving interface smoke, not semantic quality or safe deserialization."""
    if [str(x) for x in model.classes_] not in (['egyptian','msa'],['msa','egyptian']) or not callable(getattr(model,'predict_proba',None)):
        raise ValueError('Model interface/labels mismatch')
    rows=model.predict_proba(['نص تجريبي صالح'])
    if len(rows)!=1 or len(rows[0])!=2:raise ValueError('Model probability shape mismatch')
    values=[float(x) for x in rows[0]]
    if any(not math.isfinite(x) or not 0<=x<=1 for x in values) or not math.isclose(sum(values),1,abs_tol=1e-6):
        raise ValueError('Model probability smoke failed')


def load_model():
    global _MODEL, _MODEL_SHA256
    with _LOAD_LOCK:
        if _MODEL is None:
            try:
                # Exact loaded bytes identify this process's cached model, even
                # when an operator replaces the serving file later.
                raw=(config.MODEL_DIR / 'model.joblib').read_bytes()
                candidate=joblib.load(io.BytesIO(raw))
                validate_model(candidate)
            except Exception as exc:
                raise ModelUnavailable('Model unavailable') from exc
            _MODEL_SHA256=hashlib.sha256(raw).hexdigest()
            _MODEL=candidate
    return _MODEL


def predict(text: str) -> dict:
    if not isinstance(text,str) or not 0<len(text)<=4000 or not normalize_key(text):
        raise InvalidText('text must contain 1..4000 characters and nonblank normalized content')
    model=load_model()
    try:
        rows=model.predict_proba([text])
        if len(rows)!=1:raise ValueError('Expected one probability row')
        proba=[float(x) for x in rows[0]]
        labels=[str(x) for x in model.classes_]
        if len(proba)!=2 or set(labels)!={'egyptian','msa'} or any(not math.isfinite(x) or not 0<=x<=1 for x in proba) or not math.isclose(sum(proba),1,abs_tol=1e-6):
            raise ValueError('Invalid class probabilities')
    except Exception as exc:
        raise ModelUnavailable('Model prediction unavailable') from exc
    best=max(range(len(proba)),key=proba.__getitem__)
    return {
        'label':labels[best],
        'confidence':round(proba[best],4),
        'probabilities':{labels[i]:round(p,4) for i,p in enumerate(proba)},
        'model_sha256':_MODEL_SHA256,
    }
