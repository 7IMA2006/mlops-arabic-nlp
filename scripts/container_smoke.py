"""Authored-seed train, explicit demo promotion and API contract, no network."""
import json
from pathlib import Path
from fastapi.testclient import TestClient
from egyptian_nlp import config,predict
from egyptian_nlp.train import train
from egyptian_nlp.promote import promote
from egyptian_nlp.serve import app

client=TestClient(app,headers={'X-API-Key':'container-demo-only'})
assert client.get('/health').status_code==503
result=train()
assert client.get('/health').status_code==503
published=promote(Path(result['model_path']).parent)
assert client.get('/health').status_code==200
r=client.post('/predict',json={'text':'ازيك يا صاحبي'})
assert r.status_code==200 and r.json()['model_sha256']==published['sha256']
assert client.get('/metrics').status_code==200
print(json.dumps(dict(scope='authored 100-row seed operational smoke, not external corpus evaluation or production approval',health_before=503,health_after_train=503,health_after_demo_promotion=200,prediction_status=r.status_code,loaded_hash_matches=True)))
