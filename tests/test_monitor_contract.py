import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from egyptian_nlp.data import load_current_batch

spec=importlib.util.spec_from_file_location('monitor',Path(__file__).parents[1]/'scripts/monitor.py')
monitor=importlib.util.module_from_spec(spec);spec.loader.exec_module(monitor)

@pytest.mark.parametrize('a,b',[([0,0],[1,2]),([1,2],[0,0]),([1,-1],[1,1]),([1,float('nan')],[1,2]),([1],[1,2]),([],[])])
def test_undefined_psi_rejected(a,b):
    with pytest.raises(ValueError):monitor.psi(np.array(a),np.array(b))


def test_valid_psi_finite_and_identity_zero():
    assert monitor.psi(np.array([1,2]),np.array([1,2]))==pytest.approx(0)
    assert np.isfinite(monitor.psi(np.array([0,10]),np.array([10,0])))

@pytest.mark.parametrize('values',[[],[None],['   '],['ـًَُ'],['x'*10001]])
def test_invalid_current_batches(tmp_path,values):
    path=tmp_path/'current.csv';pd.DataFrame({'text':values}).to_csv(path,index=False)
    with pytest.raises(ValueError):load_current_batch(path)


def test_zero_overlap_not_false_finite_psi(tmp_path,monkeypatch,capsys):
    path=tmp_path/'current.csv';pd.DataFrame({'text':['zzzzzzzzzz']}).to_csv(path,index=False)
    monkeypatch.setattr('sys.argv',['monitor','--current',str(path)])
    with pytest.raises(SystemExit) as exc:monitor.main()
    assert exc.value.code==3
    assert 'insufficient_overlap' in capsys.readouterr().out
