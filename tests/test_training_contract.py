import pandas as pd
import pytest
from egyptian_nlp.data import load_dataset
from egyptian_nlp.train import build_pipeline


def valid():return pd.DataFrame({'text':['ازيك','عامل ايه','كيف حالك','أهلا بك'],'label':['egyptian','egyptian','msa','msa']})

def test_parameters_are_not_ignored():
    p=build_pipeline(100, .25)
    assert p.named_steps['clf'].C==.25
    union=p.named_steps['features'].transformer_list
    assert [v.max_features for _,v in union]==[40,60]

@pytest.mark.parametrize('c',[0,-1,float('nan'),float('inf')])
def test_invalid_c(c):
    with pytest.raises(ValueError):build_pipeline(c=c)

@pytest.mark.parametrize('kind',['missing','empty','label','conflict','single_class'])
def test_bad_training_data(tmp_path,kind):
    df=valid()
    if kind=='missing':df.loc[0,'text']=None
    if kind=='empty':df.loc[0,'text']='   '
    if kind=='label':df.loc[0,'label']='unknown'
    if kind=='conflict':df.loc[2,'text']=df.loc[0,'text']
    if kind=='single_class':df['label']='msa'
    path=tmp_path/'bad.csv';df.to_csv(path,index=False)
    with pytest.raises(ValueError):load_dataset(path)


def test_duplicate_text_cannot_inflate_cv(tmp_path):
    df=valid();df=pd.concat([df,df.iloc[[0]]],ignore_index=True)
    path=tmp_path/'dup.csv';df.to_csv(path,index=False)
    assert len(load_dataset(path))==4

@pytest.mark.parametrize('c',[True,10**1000,1e7])
def test_bool_and_extreme_c_rejected(c):
    with pytest.raises(ValueError):build_pipeline(c=c)
