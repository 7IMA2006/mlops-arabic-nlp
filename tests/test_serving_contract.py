from fastapi.testclient import TestClient
from egyptian_nlp import serve

def test_prediction_fails_closed(monkeypatch):
    c=TestClient(serve.app);monkeypatch.delenv('ENLP_API_KEY',raising=False)
    assert c.post('/predict',json={'text':'hello'}).status_code==503
    monkeypatch.setenv('ENLP_API_KEY','test-only')
    assert c.post('/predict',json={'text':'hello'}).status_code==401

def test_readiness_does_not_lie(monkeypatch):
    def broken():raise FileNotFoundError('private path')
    monkeypatch.setattr(serve.predict,'load_model',broken)
    r=TestClient(serve.app).get('/health')
    assert r.status_code==503 and 'private' not in r.text

def test_prediction_bounds(monkeypatch):
    monkeypatch.setenv('ENLP_API_KEY','test-only')
    c=TestClient(serve.app,headers={'X-API-Key':'test-only'})
    for text in ['', 'a'*4001]:assert c.post('/predict',json={'text':text}).status_code==422
