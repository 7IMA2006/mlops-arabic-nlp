import hashlib
import joblib
import pytest
from fastapi.testclient import TestClient
from egyptian_nlp import config,predict,serve
from egyptian_nlp.train import build_pipeline

@pytest.mark.parametrize('text',['','   ','\n\t','ـًَُ','x'*4001,None])
def test_bad_direct_input_never_loads_model(monkeypatch,text):
    def unexpected():raise AssertionError('must validate first')
    monkeypatch.setattr(predict,'load_model',unexpected)
    with pytest.raises(predict.InvalidText):predict.predict(text)

@pytest.mark.parametrize('row',[[float('nan'),.5],[-.1,1.1],[.2,.2],[1.],['bad',.5]])
def test_bad_probabilities_fail_closed(monkeypatch,row):
    class Fake:
        classes_=['egyptian','msa']
        def predict_proba(self,texts):return [row]
    monkeypatch.setattr(predict,'load_model',lambda:Fake())
    with pytest.raises(predict.ModelUnavailable):predict.predict('نص صالح')


def test_fingerprint_refers_to_loaded_bytes_not_replaced_file(tmp_path,monkeypatch):
    model=build_pipeline(100)
    model.fit(['ازيك صاحبي','عايز اكل دلوقتي','كيف حالك','أرغب في الطعام'],['egyptian','egyptian','msa','msa'])
    path=tmp_path/'model.joblib';joblib.dump(model,path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(config,'MODEL_DIR',tmp_path)
    monkeypatch.setattr(predict,'_MODEL',None)
    monkeypatch.setattr(predict,'_MODEL_SHA256',None)
    first=predict.predict('ازيك صاحبي')
    path.write_bytes(b'not the loaded model')
    second=predict.predict('ازيك صاحبي')
    assert first['model_sha256']==second['model_sha256']==digest
    assert first['probabilities']==second['probabilities']


def test_api_blank_and_unavailable_do_not_leak_internal_details(monkeypatch):
    monkeypatch.setenv('ENLP_API_KEY','test-only')
    c=TestClient(serve.app,headers={'X-API-Key':'test-only'})
    for text in ['  ','ـًَُ']:assert c.post('/predict',json={'text':text}).status_code==422
    def broken(text):raise predict.ModelUnavailable('private path and error')
    monkeypatch.setattr(predict,'predict',broken)
    r=c.post('/predict',json={'text':'نص صالح'})
    assert r.status_code==503 and 'private' not in r.text


def test_unusable_model_never_becomes_healthy(tmp_path,monkeypatch):
    from tests.test_candidate_publication import InvalidProbabilityModel
    joblib.dump(InvalidProbabilityModel(),tmp_path/'model.joblib')
    monkeypatch.setattr(config,'MODEL_DIR',tmp_path)
    monkeypatch.setattr(predict,'_MODEL',None)
    assert TestClient(serve.app).get('/health').status_code==503


def test_extra_input_fields_and_unicode_key_fail_closed(monkeypatch):
    monkeypatch.setenv('ENLP_API_KEY','test-only')
    c=TestClient(serve.app,headers={'X-API-Key':'test-only'})
    assert c.post('/predict',json=dict(text='نص صالح',model='other')).status_code==422
    monkeypatch.setenv('ENLP_API_KEY','non-ascii-\u00e9')
    assert c.get('/metrics').status_code==401
