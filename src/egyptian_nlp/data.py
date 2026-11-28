from __future__ import annotations

import pandas as pd

from . import config


def load_dataset(path=None) -> pd.DataFrame:
    """Load a text,label CSV. Defaults to the committed seed dataset."""
    df = pd.read_csv(path or config.SEED_DATA)
    if not {"text", "label"} <= set(df.columns):
        raise ValueError("dataset must have text and label columns")
    return df.dropna().reset_index(drop=True)
