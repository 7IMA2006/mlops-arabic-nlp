"""Explicit offline operator promotion of a trusted local candidate. Restart API."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import joblib
from . import config
from .predict import validate_model


def promote(candidate,model_dir=None):
    candidate=Path(candidate)
    destination=Path(model_dir or config.MODEL_DIR)
    manifest=json.loads((candidate/'manifest.json').read_text())
    source=candidate/'model.joblib'
    # Read once; validation and publication refer to the exact same bytes.
    raw=source.read_bytes()
    if not isinstance(manifest,dict) or type(manifest.get('schema')) is not int or manifest['schema']!=1 or hashlib.sha256(raw).hexdigest()!=manifest.get('sha256'):
        raise ValueError('Candidate checksum/schema mismatch')
    if manifest.get('labels') not in (['egyptian','msa'],['msa','egyptian']):
        raise ValueError('Candidate labels do not match serving contract')
    # joblib is executable serialization: only operator-trusted local files.
    import io
    model=joblib.load(io.BytesIO(raw))
    validate_model(model)
    destination.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.model-',dir=destination)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
        os.replace(tmp,destination/'model.joblib')
    finally:
        Path(tmp).unlink(missing_ok=True)
    return {'model_path':str(destination/'model.joblib'),'sha256':manifest['sha256'],'run_id':manifest.get('run_id')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('candidate')
    a=p.parse_args();print(json.dumps(promote(a.candidate),indent=2))
