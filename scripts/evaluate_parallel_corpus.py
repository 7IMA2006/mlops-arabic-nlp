"""Reproducible external-corpus experiment. Never overwrites serving model."""
import argparse, hashlib, json, re, unicodedata
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from egyptian_nlp.train import build_pipeline


def normalized(text):
    text=unicodedata.normalize('NFKC',str(text))
    text=re.sub('[\u064b-\u065f\u0670\u0640]','',text)
    return re.sub(r'[^\w]+','',text).lower()


def prepare(frame):
    frame=frame.dropna().reset_index(drop=True)
    # Connected components keep either side's repeated normalized text together.
    parent=list(range(len(frame)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    seen={};labels={}
    for i,row in frame.iterrows():
        for col,label in [('egyptian_arabic','egyptian'),('formal_arabic','msa')]:
            key=normalized(row[col]);labels.setdefault(key,set()).add(label)
            if key in seen:parent[root(i)]=root(seen[key])
            else:seen[key]=i
    records=[];dedup=set();ambiguous=0
    for i,row in frame.iterrows():
        for col,label in [('egyptian_arabic','egyptian'),('formal_arabic','msa')]:
            key=normalized(row[col])
            if not key or len(labels[key])>1:ambiguous+=1;continue
            if key in dedup:continue
            dedup.add(key);records.append(dict(text=row[col],label=label,group=root(i),normalized=key))
    return pd.DataFrame(records),ambiguous


def evaluate(source,output):
    df,ambiguous=prepare(pd.read_csv(source))
    tr,rest=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(df,groups=df.group))
    held=df.iloc[rest];dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=43).split(held,groups=held.group))
    splits={'train':df.iloc[tr],'dev':held.iloc[dev],'test':held.iloc[test]}
    assert not(set(splits['train'].normalized)&set(splits['test'].normalized))
    model=build_pipeline();model.fit(splits['train'].text,splits['train'].label)
    result={'source_sha256':hashlib.sha256(Path(source).read_bytes()).hexdigest(),'seed':42,'cross_label_or_empty_rows_removed':ambiguous,'splits':{},'metrics':{}}
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    for name,data in splits.items():
        result['splits'][name]={'rows':len(data),'labels':data.label.value_counts().to_dict(),'groups':int(data.group.nunique())}
        # Hash-only manifests avoid redistributing third-party sentences.
        (out/(name+'-hashes.txt')).write_text('\n'.join(hashlib.sha256(x.encode()).hexdigest() for x in sorted(data.normalized)))
        if name!='train':
            pred=model.predict(data.text)
            result['metrics'][name]={'accuracy':accuracy_score(data.label,pred),'macro_f1':f1_score(data.label,pred,average='macro'),'confusion_labels':['egyptian','msa'],'confusion_matrix':confusion_matrix(data.label,pred,labels=['egyptian','msa']).tolist()}
    (out/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',default='evidence/parallel-corpus');a=p.parse_args();evaluate(a.source,a.output)
