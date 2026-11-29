"""Train the dialect classifier with full MLflow tracking."""
from __future__ import annotations

import argparse
import hashlib
import math
import json
from pathlib import Path

import joblib
import mlflow
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

from . import config, data


def build_pipeline(max_features: int = 10000, c: float = 2.0) -> Pipeline:
    if type(max_features) is not int or max_features<10:raise ValueError('max_features must be integer >=10')
    if type(c) not in (int,float) or not 0<c<=1e6 or not math.isfinite(c):raise ValueError('c must be finite and positive')
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=int(max_features*.4))),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=max_features-int(max_features*.4))),
        ]
    )
    return Pipeline([("features", features), ("clf", LogisticRegression(C=c, max_iter=1000))])


def train(dataset_path=None) -> dict:
    df = data.load_dataset(dataset_path)
    pipe = build_pipeline()

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT)

    with mlflow.start_run(run_name="tfidf-logreg"):
        mlflow.log_param("dataset", str(dataset_path or config.SEED_DATA))
        mlflow.log_param("rows", len(df))
        mlflow.log_param("dataset_sha256",hashlib.sha256(Path(dataset_path or config.SEED_DATA).read_bytes()).hexdigest())
        mlflow.log_param("seed",42)
        mlflow.log_param("C",2.0)
        mlflow.log_param("features_total",10000)
        mlflow.log_param("vectorizer", "word(1,2) + char_wb(3,5)")

        n_splits = min(5, df["label"].value_counts().min())
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        preds = cross_val_predict(pipe, df["text"], df["label"], cv=cv)
        acc = accuracy_score(df["label"], preds)
        f1 = f1_score(df["label"], preds, pos_label="egyptian")
        mlflow.log_metric("cv_accuracy", acc)
        mlflow.log_metric("cv_f1_egyptian", f1)

        pipe.fit(df["text"], df["label"])
        # Training never replaces the model read by serving.
        run_id=mlflow.active_run().info.run_id
        candidate_dir=config.MODEL_DIR / "candidates" / run_id
        candidate_dir.mkdir(parents=True,exist_ok=False)
        model_path=candidate_dir / "model.joblib"
        joblib.dump(pipe, model_path)
        manifest={"schema":1,"run_id":run_id,
                  "sha256":hashlib.sha256(model_path.read_bytes()).hexdigest(),
                  "dataset_sha256":hashlib.sha256(Path(dataset_path or config.SEED_DATA).read_bytes()).hexdigest(),
                  "labels":[str(x) for x in pipe.classes_],
                  "cv_accuracy":float(acc),"cv_f1_egyptian":float(f1)}
        (candidate_dir / "manifest.json").write_text(json.dumps(manifest,indent=2))
        mlflow.log_artifact(str(model_path))
        mlflow.sklearn.log_model(pipe, artifact_path="sklearn-model", registered_model_name="egyptian-dialect-classifier")

    print(f"cv_accuracy={acc:.3f} cv_f1={f1:.3f} -> {model_path}")
    return {"cv_accuracy": acc, "cv_f1_egyptian": f1, "model_path": str(model_path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    args = parser.parse_args()
    train(args.dataset)
