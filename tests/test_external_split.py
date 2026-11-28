import importlib.util
from pathlib import Path
import pandas as pd
spec=importlib.util.spec_from_file_location('eval_external',Path(__file__).parents[1]/'scripts/evaluate_parallel_corpus.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

def test_connected_pairs_share_group_and_conflicts_removed():
    frame=pd.DataFrame({'egyptian_arabic':['ا','ا','ج','مشترك'],'formal_arabic':['ب','ت','ت','مشترك']})
    prepared,removed=mod.prepare(frame)
    assert prepared.group.nunique()==1
    assert removed==2
    assert len(prepared)==4
    assert prepared.normalized.is_unique
