"""Data drift monitor: PSI between reference and current text distributions.

PSI (population stability index) over character n-gram frequencies from the
training data vs. a new batch. PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 drift.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from egyptian_nlp import data


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-6) -> float:
    e = np.maximum(expected / expected.sum(), eps)
    a = np.maximum(actual / actual.sum(), eps)
    return float(np.sum((e - a) * np.log(e / a)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", required=True, help="CSV with a text column")
    args = parser.parse_args()

    reference = data.load_dataset()["text"]
    current = pd.read_csv(args.current)["text"]

    vectorizer = CountVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    ref_counts = np.asarray(vectorizer.fit_transform(reference).sum(axis=0)).ravel()
    cur_counts = np.asarray(vectorizer.transform(current).sum(axis=0)).ravel()

    value = psi(ref_counts.astype(float), cur_counts.astype(float))
    status = "stable" if value < 0.1 else ("watch" if value < 0.25 else "drift")
    print(json.dumps({"psi": round(value, 4), "status": status}, ensure_ascii=False))
    if status == "drift":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
