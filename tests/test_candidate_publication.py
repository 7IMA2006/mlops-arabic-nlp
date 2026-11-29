import hashlib
import json
import joblib
import pytest
from egyptian_nlp import promote
from egyptian_nlp.train import build_pipeline


def candidate(tmp_path):
    root=tmp_path/'candidate';root.mkdir()
    model=build_pipeline(100)
    model.fit(['ازيك يا صاحبي','عايز اكل دلوقتي','كيف حالك اليوم','أرغب في الطعام'],['egyptian','egyptian','msa','msa'])
    joblib.dump(model,root/'model.joblib')
    manifest=dict(schema=1,sha256=hashlib.sha256((root/'model.joblib').read_bytes()).hexdigest(),labels=['egyptian','msa'],run_id='test-run')
    (root/'manifest.json').write_text(json.dumps(manifest))
    return root


def test_candidate_is_promoted_with_identical_bytes(tmp_path):
    root=candidate(tmp_path);target=tmp_path/'serving'
    result=promote.promote(root,target)
    assert (target/'model.joblib').read_bytes()==(root/'model.joblib').read_bytes()
    assert result['run_id']=='test-run'


def test_bad_checksum_cannot_replace_active_model(tmp_path):
    root=candidate(tmp_path);target=tmp_path/'serving';target.mkdir()
    (target/'model.joblib').write_bytes(b'old-active-bytes')
    (root/'model.joblib').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):promote.promote(root,target)
    assert (target/'model.joblib').read_bytes()==b'old-active-bytes'


def test_failed_replace_preserves_active_and_cleans_temp(tmp_path,monkeypatch):
    root=candidate(tmp_path);target=tmp_path/'serving';target.mkdir()
    (target/'model.joblib').write_bytes(b'old-active-bytes')
    def fail(*a):raise OSError('injected publish failure')
    monkeypatch.setattr(promote.os,'replace',fail)
    with pytest.raises(OSError):promote.promote(root,target)
    assert list(target.iterdir())==[target/'model.joblib']
    assert (target/'model.joblib').read_bytes()==b'old-active-bytes'


class InvalidProbabilityModel:
    classes_=['egyptian','msa']
    def predict_proba(self,texts):return [[float('nan'),.5]]


def test_callable_but_unusable_candidate_cannot_replace_active(tmp_path):
    root=candidate(tmp_path);target=tmp_path/'serving';target.mkdir()
    (target/'model.joblib').write_bytes(b'active')
    joblib.dump(InvalidProbabilityModel(),root/'model.joblib')
    m=json.loads((root/'manifest.json').read_text())
    m['sha256']=hashlib.sha256((root/'model.joblib').read_bytes()).hexdigest()
    (root/'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match='probability'):promote.promote(root,target)
    assert (target/'model.joblib').read_bytes()==b'active'


@pytest.mark.parametrize('manifest',[None,[],{'schema':True},dict(schema=1,labels=[{}])])
def test_manifest_contract(tmp_path,manifest):
    root=candidate(tmp_path)
    (root/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError):promote.promote(root,tmp_path/'out')
