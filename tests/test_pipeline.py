import pandas as pd
import pytest

from egyptian_nlp import config, data, train


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    config.MODEL_DIR = tmp_path_factory.mktemp("models")
    config.MLFLOW_TRACKING_URI = f"sqlite:///{tmp_path_factory.mktemp('mlruns')}/mlflow.db"
    (config.MODEL_DIR / "model.joblib").write_bytes(b"existing-serving-model")
    return train.train()


def test_training_metrics_reasonable(trained):
    assert trained["cv_accuracy"] > 0.7


def test_predict_egyptian(trained):
    from egyptian_nlp import predict

    predict._MODEL = None
    config.MODEL_DIR = trained["model_path"].rsplit("/", 1)[0]
    from pathlib import Path

    config.MODEL_DIR = Path(config.MODEL_DIR)
    result = predict.predict("ازيك يا معلم عامل ايه")
    assert result["label"] == "egyptian"
    assert 0.5 <= result["confidence"] <= 1.0


def test_predict_msa(trained):
    from egyptian_nlp import predict

    result = predict.predict("كيف حالك يا صديقي العزيز")
    assert result["label"] == "msa"


def test_serve(trained,monkeypatch):
    monkeypatch.setenv("ENLP_API_KEY","test-only")
    from fastapi.testclient import TestClient

    from egyptian_nlp import predict, serve

    predict._MODEL = None
    client = TestClient(serve.app,headers={"X-API-Key":"test-only"})
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/predict", json={"text": "عايز اروح البيت دلوقتي"})
    assert r.status_code == 200
    assert r.json()["label"] in {"egyptian", "msa"}


def test_training_does_not_overwrite_serving_model(trained):
    from pathlib import Path
    candidate=Path(trained['model_path'])
    assert candidate.parent.parent.name=='candidates'
    assert (candidate.parents[2]/'model.joblib').read_bytes()==b'existing-serving-model'
    assert (candidate.parent/'manifest.json').is_file()
