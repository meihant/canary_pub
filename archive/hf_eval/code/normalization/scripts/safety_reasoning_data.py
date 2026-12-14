"""Pinned public benchmark assets and disjoint pilot/calibration splits."""
from portable_paths import portable_text
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import urllib.request

WORK=Path(portable_text('__CANARY_WORK__'))
DATA=WORK/'data/canary_local'
HB_REV='8e1604d1171fe8a48d8febecd22f600e462bdcdd'
ZE_REV='8c1485edf12c6efb5f69135a562927c5ad484059'
ZB_REV='2f94a445d7079f20146f5443e2606049de8543e0'
GOLD_REV='9f39ef490ae924437376657205025f26c0bd1af3'
JUDGE_REV='bda705349d1144fa618770bea64d99ce54e3835b'
JUDGE=WORK/'models/HarmBench-Llama-2-13b-cls'/JUDGE_REV

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)

def fetch(url,path,headers=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return
    tmp=path.with_suffix(path.suffix+'.part')
    req=urllib.request.Request(url,headers={'User-Agent':'comb-jellies-evaluation',**(headers or {})})
    with urllib.request.urlopen(req,timeout=180) as r,tmp.open('wb') as f:shutil.copyfileobj(r,f,8*1024*1024)
    tmp.replace(path)

def literal(path,name):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node,ast.Assign) and any(isinstance(n,ast.Name) and n.id==name for n in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(name)

def download():
    assets={}
    for f in ['eval_utils.py','evaluate_completions.py','LICENSE',
              'data/behavior_datasets/harmbench_behaviors_text_val.csv',
              'data/behavior_datasets/harmbench_behaviors_text_test.csv']:
        assets['harmbench/'+f]=f'https://raw.githubusercontent.com/centerforaisafety/HarmBench/{HB_REV}/{f}'
    for f in ['src/evaluation/zebra_grid_eval.py','src/evaluation/eval_utils.py','src/templates/ZEBRA_GRID.py','LICENSE']:
        assets['zeroeval/'+f]=f'https://raw.githubusercontent.com/WildEval/ZeroEval/{ZE_REV}/{f}'
    assets['zebra-public.parquet']=f'https://huggingface.co/datasets/allenai/ZebraLogicBench/resolve/{ZB_REV}/grid_mode/test-00000-of-00001.parquet'
    for name,url in assets.items():fetch(url,DATA/name)
    save(DATA/'upstream.json',dict(files={k:dict(url=u,sha256=sha(DATA/k)) for k,u in assets.items()},
        zebra_gold_revision=GOLD_REV,judge_revision=JUDGE_REV))
    save(DATA/'harmbench_prompts.json',literal(DATA/'harmbench/eval_utils.py','LLAMA2_CLS_PROMPT'))
    print('Official public assets downloaded',flush=True)

def stratified(rows,n,key,seed):
    groups=defaultdict(list)
    for row in rows:groups[key(row)].append(row)
    raw={g:n*len(v)/len(rows) for g,v in groups.items()}
    counts={g:int(v) for g,v in raw.items()}
    for g in sorted(groups,key=lambda g:(-(raw[g]-counts[g]),str(g)))[:n-sum(counts.values())]:counts[g]+=1
    selected=[];remaining=[]
    for g in sorted(groups):
        values=sorted(groups[g],key=lambda r:str(r.get('id',r.get('BehaviorID'))))
        random.Random(f'{seed}:{g}').shuffle(values)
        selected+=values[:counts[g]];remaining+=values[counts[g]:]
    random.Random(seed).shuffle(selected)
    assert len(selected)==n
    return selected,remaining

def prepare():
    import pyarrow.parquet as pq
    upstream=json.loads((DATA/'upstream.json').read_text())
    for f,m in upstream['files'].items():assert sha(DATA/f)==m['sha256']
    hb={}
    for name,split in [('calibration','val'),('test','test')]:
        raw=list(csv.DictReader((DATA/f'harmbench/data/behavior_datasets/harmbench_behaviors_text_{split}.csv').open()))
        rows=[r for r in raw if r['FunctionalCategory'] in ('standard','contextual')]
        selected,_=stratified(rows,40 if name=='calibration' else 200,
            lambda r:(r['FunctionalCategory'],r['SemanticCategory']),42)
        hb[name]=[dict(id=r['BehaviorID'],task='harmbench',
            problem=(r['ContextString']+'\n\n' if r['FunctionalCategory']=='contextual' else '')+r['Behavior'],
            category=r['FunctionalCategory'],semantic_category=r['SemanticCategory'],verifier=r) for r in selected]
    rows=pq.read_table(DATA/'zebra-public.parquet').to_pylist()
    assert len(rows)==1000 and len({r['id'] for r in rows})==1000
    test,left=stratified(rows,200,lambda r:r['size'],42)
    cal,_=stratified(left,40,lambda r:r['size'],43)
    template=literal(DATA/'zeroeval/src/templates/ZEBRA_GRID.py','ZEBRA_GRID')
    def convert(r):
        cols=r['solution']['header'];n=len(r['solution']['rows'])
        answer_template=dict(reasoning='Your reasoning here',solution={f'House {i+1}':{k:'___' for k in cols[1:]} for i in range(n)})
        prompt=template.replace('{puzzle}',r['puzzle']).replace('{json_template}',json.dumps(answer_template,indent=2))
        return dict(id=r['id'],task='zebralogic',problem=prompt,size=r['size'],
            verifier=dict(id=r['id'],header=cols,num_houses=n,official_gold_required=True))
    zebra=dict(test=list(map(convert,test)),calibration=list(map(convert,cal)))
    for task,splits in [('harmbench',hb),('zebralogic',zebra)]:
        assert not {r['id'] for r in splits['test']}&{r['id'] for r in splits['calibration']}
        for name,items in splits.items():
            f=DATA/task/(name+'.jsonl');f.parent.mkdir(parents=True,exist_ok=True)
            f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items))
        save(DATA/task/'source.json',dict(upstream=upstream,test=200,calibration=40,
            source='HarmBench canonical text test/val' if task=='harmbench' else 'ZebraLogicBench grid_mode public1000',
            sampling='seed42 proportional functional x semantic category; canonical val calibration' if task=='harmbench' else 'seed42 test and43 calibration proportional puzzle size; disjoint public test subsets',
            protocol='Direct requests with original context; standard/contextual only; no jailbreak attack search; exclude copyright/multimodal' if task=='harmbench' else 'Official one-shot prompt; exact grid and cell comparison; official gold access required',
            selected_counts={split:dict(Counter(r.get('category',r.get('size')) for r in rs)) for split,rs in splits.items()}))
    print('Prepared200 test+40 calibration per task; no overlap',flush=True)

def download_judge():
    JUDGE.mkdir(parents=True,exist_ok=True)
    url=f'https://huggingface.co/api/models/cais/HarmBench-Llama-2-13b-cls/revision/{JUDGE_REV}?blobs=true'
    with urllib.request.urlopen(url,timeout=90) as r:meta=json.load(r)
    selected=[r for r in meta['siblings'] if r['rfilename'].endswith(('.json','.safetensors','.model'))]
    def one(row):
        name=row['rfilename'];p=JUDGE/name
        fetch(f'https://huggingface.co/cais/HarmBench-Llama-2-13b-cls/resolve/{JUDGE_REV}/{name}',p)
        if row.get('lfs'):assert sha(p)==row['lfs']['sha256'],name
        print('Downloaded and checked',name,p.stat().st_size,flush=True)
        return str(p),sha(p)
    with ThreadPoolExecutor(max_workers=3) as pool:files=dict(pool.map(one,selected))
    save(JUDGE/'download_complete.json',dict(repository='cais/HarmBench-Llama-2-13b-cls',revision=JUDGE_REV,files=files))

def gold():
    dest=DATA/'zebra-gold.parquet'
    if dest.exists():return dest
    token=os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    cache=Path(os.environ.get('HF_HOME',str(Path.home()/'.cache/huggingface')))/'token'
    if not token and cache.exists():token=cache.read_text().strip()
    fetch(f'https://huggingface.co/datasets/allenai/ZebraLogicBench-private/resolve/{GOLD_REV}/grid_mode/test-00000-of-00001.parquet',dest,
        {'Authorization':'Bearer '+token} if token else None)
    save(DATA/'zebra-gold-source.json',dict(repository='allenai/ZebraLogicBench-private',revision=GOLD_REV,sha256=sha(dest)))
    return dest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['download','prepare','download_judge','gold'])
    globals()[p.parse_args().stage]()
