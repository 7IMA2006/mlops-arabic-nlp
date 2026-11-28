from __future__ import annotations
import re,unicodedata
import pandas as pd
from . import config


def normalize_key(text):
    text=unicodedata.normalize('NFKC',text)
    text=re.sub('[\u064b-\u065f\u0670\u0640]','',text)
    return re.sub(r'\s+',' ',text).strip().lower()


def load_dataset(path=None) -> pd.DataFrame:
    """Fail closed on invalid labels/text; collapse normalized duplicate records."""
    df=pd.read_csv(path or config.SEED_DATA)
    if not {'text','label'}<=set(df.columns):raise ValueError('dataset must have text and label columns')
    if df[['text','label']].isna().any().any():raise ValueError('missing text or label')
    if not df.text.map(lambda x:isinstance(x,str) and 0<len(x.strip())<=10000).all():
        raise ValueError('text must contain 1..10000 nonblank characters')
    if not df.label.isin(['egyptian','msa']).all():raise ValueError('labels must be egyptian or msa')
    df=df[['text','label']].copy();df['_key']=df.text.map(normalize_key)
    if df._key.eq('').any():raise ValueError('empty normalized text')
    if (df.groupby('_key').label.nunique()>1).any():raise ValueError('conflicting labels for normalized text')
    df=df.drop_duplicates('_key').drop(columns='_key').reset_index(drop=True)
    counts=df.label.value_counts()
    if set(counts.index)!={'egyptian','msa'} or counts.min()<2:
        raise ValueError('at least two unique texts per class are required')
    return df


def load_current_batch(path):
    """Unlabeled monitor inputs use the same text validity as training."""
    df=pd.read_csv(path)
    if 'text' not in df.columns or df.empty:raise ValueError('nonempty text column required')
    if not df.text.map(lambda x:isinstance(x,str) and 0<len(x)<=10000 and bool(normalize_key(x))).all():
        raise ValueError('current text must contain 1..10000 characters and nonblank normalized content')
    return df[['text']].copy()
