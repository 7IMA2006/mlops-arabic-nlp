from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient
from egyptian_nlp import serve
from egyptian_nlp.metrics import Metrics


def test_protected_metrics_bounded_labels_no_text(monkeypatch):
    monkeypatch.setenv('ENLP_API_KEY','test-only')
    monkeypatch.setattr(serve,'metrics',Metrics())
    c=TestClient(serve.app)
    assert c.get('/metrics').status_code==401
    c.get('/private/path?token=must-not-leak')
    c.post('/predict',json={'text':'private text must not leak'})
    r=c.get('/metrics',headers={'X-API-Key':'test-only'})
    assert r.status_code==200
    assert 'route="other"' in r.text and 'status="401"' in r.text
    assert 'private' not in r.text and 'token' not in r.text
    monkeypatch.delenv('ENLP_API_KEY')
    assert c.get('/metrics').status_code==503


def test_threaded_counts_and_label_boundaries():
    metrics=Metrics()
    def record(i):metrics.observe('/arbitrary-'+str(i),200,.01)
    with ThreadPoolExecutor(8) as pool:list(pool.map(record,range(1000)))
    assert metrics.counts=={('other','200'):1000}
    assert '1000' in metrics.render()
