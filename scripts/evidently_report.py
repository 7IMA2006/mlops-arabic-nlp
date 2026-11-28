"""Compare text-length and punctuation distributions with Evidently."""
import argparse
from pathlib import Path
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from egyptian_nlp.data import load_dataset,load_current_batch

def features(frame):
    text=frame['text'].astype(str)
    return pd.DataFrame({'characters':text.str.len().astype(float),'words':text.str.split().str.len().astype(float),'question_marks':text.str.count('[?؟]').astype(float)})

def build_report(current_path, output='reports/drift.html'):
    reference=features(load_dataset())
    current=features(load_current_batch(current_path))
    report=Report([DataDriftPreset()])
    result=report.run(reference_data=reference,current_data=current)
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    result.save_html(output)
    result.save_json(str(Path(output).with_suffix('.json')))
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--current',required=True);p.add_argument('--output',default='reports/drift.html');a=p.parse_args()
    print(build_report(a.current,a.output))
