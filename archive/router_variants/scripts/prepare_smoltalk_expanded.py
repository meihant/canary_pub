"""Full pinned source pools; at most 20,000 eligible question groups per domain."""
from portable_paths import portable_text
import ast
import copy
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
import urllib.request

from comb_jellies.data import read_jsonl, sha256
from scripts.prepare_smoltalk_r2r import fingerprint, make_overlap_checker, conversation_rows
from scripts.prepare_gsm8k_router import write_rows
from scripts.run_comb_jellies_persistent import atomic_json

NAME = 'canary_local'
DOMAINS = ['math', 'code', 'instruction_following']
WORK_ROOT = Path(portable_text('__CANARY_WORK__'))


def download_pool():
    old = WORK_ROOT/'datasets/canary_local'
    dest = WORK_ROOT/'datasets/canary_local'
    spec = json.loads((old/'download_spec.json').read_text())
    tasks = [('smoltalk', f'SFT/OpenThoughts3_1.2M_think-{i:05d}-of-00113.parquet') for i in range(113)]
    tasks += [('smoltalk', n) for n in spec['smoltalk']['files'] if n.endswith('.parquet') and not n.startswith('SFT/OpenThoughts')]
    tasks += [('domains', f'data/train-{i:05d}-of-00120.parquet') for i in range(120)]
    def fetch(item):
        key, name = item
        out = dest/key/name; receipt = out.with_suffix('.parquet.download.json')
        url = f'https://huggingface.co/datasets/{spec[key]["repo"]}/resolve/{spec[key]["revision"]}/{name}'
        if receipt.exists() and out.exists():
            record = json.loads(receipt.read_text())
            assert record['url'] == url and out.stat().st_size == record['bytes']
            return record
        out.parent.mkdir(parents=True, exist_ok=True)
        previous = old/key/name
        if previous.exists() and previous.with_suffix('.parquet.download.json').exists():
            record = json.loads(previous.with_suffix('.parquet.download.json').read_text())
            assert record['url'] == url and sha256(previous) == record['sha256']
            if not out.exists(): out.symlink_to(previous)
            record = dict(record, path=str(out), reused_from=str(previous))
        else:
            for attempt in range(5):
                try:
                    temp = out.with_suffix('.partial'); digest = hashlib.sha256(); size = 0
                    request = urllib.request.Request(url, headers={'User-Agent':'comb-jellies-research'})
                    with urllib.request.urlopen(request, timeout=180) as response, temp.open('wb') as stream:
                        while chunk := response.read(4*1024*1024):
                            stream.write(chunk); digest.update(chunk); size += len(chunk)
                    temp.replace(out)
                    record = dict(path=str(out), url=url, sha256=digest.hexdigest(), bytes=size)
                    break
                except Exception:
                    if attempt == 4: raise
                    time.sleep(5*(attempt+1))
        atomic_json(receipt, record)
        print(json.dumps(dict(event='source_ready', file=name, bytes=record['bytes'])), flush=True)
        return record
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(fetch, tasks))
    atomic_json(dest/'manifest.json', dict(sources=spec, files=files,
        scope='all 113 OpenThoughts thinking SFT shards, all 120 upstream domain shards, all three IF thinking subsets'))
    return dest


def index_sources(data):
    import pyarrow.parquet as pq
    db = sqlite3.connect(data/'question_index.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS domains (id TEXT PRIMARY KEY, domain TEXT, source TEXT, file TEXT, row INTEGER)')
    db.execute('CREATE TABLE IF NOT EXISTS candidates (id TEXT PRIMARY KEY, domain TEXT, file TEXT, row INTEGER, priority TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS completed (file TEXT PRIMARY KEY)')
    for path in sorted((data/'domains/data').glob('*.parquet')):
        if db.execute('SELECT 1 FROM completed WHERE file=?',(str(path),)).fetchone(): continue
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            items=[]
            for i,r in enumerate(batch.to_pylist()):
                text=next(m['value'] for m in r['conversations'] if m['from']=='human')
                items.append((fingerprint(text),r['domain'],r['source'],str(path),offset+i))
            db.executemany('INSERT INTO domains VALUES (?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET domain=CASE WHEN domains.domain=excluded.domain THEN domains.domain ELSE "ambiguous" END',items)
            offset += len(items)
        db.execute('INSERT INTO completed VALUES (?)',(str(path),));db.commit()
        print(json.dumps(dict(event='indexed_domains',file=path.name,rows=offset)),flush=True)
    for path in sorted((data/'smoltalk/SFT').glob('*.parquet')):
        if db.execute('SELECT 1 FROM completed WHERE file=?',(str(path),)).fetchone(): continue
        offset=0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            items=[]
            for i,r in enumerate(batch.to_pylist()):
                user=next((m['content'] for m in r['messages'] if m['role']=='user'),None)
                if not user: continue
                key=fingerprint(user)
                if path.name.startswith('OpenThoughts'):
                    entry=db.execute('SELECT domain FROM domains WHERE id=?',(key,)).fetchone()
                    if not entry or entry[0] not in ('math','code'): continue
                    domain=entry[0]
                else: domain='instruction_following'
                priority=hashlib.sha256(('expanded42:'+key).encode()).hexdigest()
                items.append((key,domain,str(path),offset+i,priority))
            db.executemany('INSERT OR IGNORE INTO candidates VALUES (?,?,?,?,?)',items)
            offset += batch.num_rows
        db.execute('INSERT INTO completed VALUES (?)',(str(path),));db.commit()
        print(json.dumps(dict(event='indexed_candidates',file=path.name,rows=offset)),flush=True)
    db.execute('CREATE INDEX IF NOT EXISTS domain_priority ON candidates(domain,priority)');db.commit()
    return db


def heldout_checker(root):
    heldout=[r['problem'] for r in read_jsonl(root/'data/math500/test.jsonl')]
    heldout += [r['prompt'] for r in read_jsonl(root/'data/cross_task_sources/ifeval/instruction_following_eval/data/input_data.jsonl')]
    with gzip.open(root/'data/cross_task_sources/humaneval/data/HumanEval.jsonl.gz','rt') as stream:
        for line in stream:
            r=json.loads(line);heldout.append(r['prompt'])
            heldout += [ast.get_docstring(n) or '' for n in ast.parse(r['prompt']).body if isinstance(n,ast.FunctionDef)]
    for split in ('train','test'):
        heldout += [r['question'] for r in read_jsonl(root/f'data/gsm8k/{split}.jsonl')]
    return make_overlap_checker(heldout)


def prepare(root, budget=20000):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    root=Path(root).resolve();study=root/'results'/NAME;work=WORK_ROOT/'training'/NAME
    parent=root/'results/canary_local'
    if (study/'plan.json').exists():
        from scripts.gsm8k_official_baselines import verify
        verify(study);return study
    pp=json.loads((parent/'plan.json').read_text())
    data=download_pool(); db=index_sources(data)
    tokenizer=AutoTokenizer.from_pretrained(pp['contract']['decoder']['small'],local_files_only=True)
    overlaps=heldout_checker(root);audit=Counter(); selected=[]; pools={}
    previous={r['id']:r for split in ('train','validation') for r in read_jsonl(parent/f'input/{split}.jsonl')}
    # Randomize at question level across the full source pool, then encode only
    # enough candidates to obtain the requested number of complete references.
    for domain in DOMAINS:
        available=db.execute('SELECT COUNT(*) FROM candidates WHERE domain=?',(domain,)).fetchone()[0]
        accepted=[];offset=0
        while len(accepted)<budget and offset<available:
            count=max(2000, int((budget-len(accepted))*1.4))
            candidates=db.execute('SELECT id,file,row,priority FROM candidates WHERE domain=? ORDER BY priority LIMIT ? OFFSET ?',
                                  (domain,count,offset)).fetchall()
            offset+=len(candidates); by_file=defaultdict(dict)
            for key,file,idx,priority in candidates:by_file[file][idx]=(key,priority)
            for file,wanted in sorted(by_file.items()):
                row_offset=0
                for batch in pq.ParquetFile(file).iter_batches(batch_size=512):
                    local=[i for i in wanted if row_offset<=i<row_offset+batch.num_rows]
                    if local:
                        records=batch.to_pylist()
                        for idx in local:
                            r=records[idx-row_offset];key,priority=wanted[idx]
                            texts=[m['content'] for m in r['messages'] if m['role']=='user']
                            reason=next((v for text in texts if (v:=overlaps(text))),None)
                            if reason:audit[reason]+=1;continue
                            try:examples=conversation_rows(r,Path(file).name,idx,domain,tokenizer,32768)
                            except ValueError as exc:audit[str(exc)]+=1;continue
                            if not examples:audit['no_complete_response_within_32k']+=1;continue
                            for e in examples:
                                e['budget_bucket']=domain if domain!='instruction_following' else (
                                    'if_multi' if Path(file).name.startswith('multi_turn') else
                                    'if_system' if Path(file).name.startswith('smoltalk_system') else 'if_everyday')
                                if e['id'] in previous:
                                    old=previous[e['id']]
                                    assert all(old[k]==e[k] for k in ('messages','answer','split','domain','response_tokens'))
                                    e.clear();e.update(old)
                            accepted.append((priority,examples))
                    row_offset+=batch.num_rows
                print(json.dumps(dict(event='expanded_selection',domain=domain,candidates_checked=offset,
                    available=available,accepted=len(accepted),file=Path(file).name)),flush=True)
            accepted.sort(key=lambda item:item[0])
        chosen=accepted[:budget]
        selected.extend(r for _,examples in chosen for r in examples)
        pools[domain]=dict(requested_groups=budget,selected_groups=len(chosen),indexed_unique_groups=available,
                           candidates_checked=offset,source_exhausted=offset>=available,
                           all_eligible_used=len(chosen)<budget and offset>=available)
    db.close()
    assert all(any(r['domain']==d and r['split']==s for r in selected) for d in DOMAINS for s in ('train','validation'))
    train_groups={r['group_id'] for r in selected if r['split']=='train'}
    val_groups={r['group_id'] for r in selected if r['split']=='validation'}
    assert not train_groups & val_groups
    study.mkdir(parents=True,exist_ok=True);work.mkdir(parents=True,exist_ok=True)
    if not (study/'artifacts').exists():(study/'artifacts').symlink_to(work,target_is_directory=True)
    (work/'input').mkdir(exist_ok=True)
    if not (study/'input').exists():(study/'input').symlink_to(work/'input',target_is_directory=True)
    for split in ('train','validation'):write_rows(study/f'input/{split}.jsonl',[r for r in selected if r['split']==split])
    shards=[[] for _ in range(128)];loads=[0]*128
    for r in sorted(selected,key=lambda r:r['prompt_tokens']+r['response_tokens'],reverse=True):
        i=min(range(len(shards)),key=loads.__getitem__);shards[i].append(r);loads[i]+=r['prompt_tokens']+r['response_tokens']
    for i,rows in enumerate(shards):write_rows(study/f'input/extract-{i:02d}.jsonl',rows)
    smoke=[min((r for r in selected if r['domain']==d and r['split']==s),key=lambda r:r['prompt_tokens']+r['response_tokens'])
           for d in DOMAINS for s in ('train','validation')]
    write_rows(study/'input/smoke.jsonl',smoke)
    snapshot=study/'code_snapshot'
    shutil.copytree(parent/'code_snapshot',snapshot,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    code_root=Path(__file__).resolve().parents[1]
    for folder in ('comb_jellies','scripts','tests'):
        for src in (code_root/folder).rglob('*'):
            if src.is_file() and src.suffix in ('.py','.sh'):
                out=snapshot/src.relative_to(code_root);out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,out)
    reused=0
    for row in selected:
        if row['id'] not in previous:continue
        assert row==previous[row['id']]
        src=parent/f'artifacts/labels/{row["split"]}/{row["id"]}.pt'
        if not src.exists() or not src.with_suffix('.json').exists():continue
        meta=json.loads(src.with_suffix('.json').read_text())
        assert meta['contract']==pp['contract']
        for ext in ('.pt','.json'):
            out=work/f'labels/{row["split"]}/{row["id"]}{ext}'
            out.parent.mkdir(parents=True,exist_ok=True)
            if not out.exists():out.symlink_to(src.with_suffix(ext).resolve())
        reused+=1
    counts={d:{s:dict(conversations=len({r['group_id'] for r in selected if r['domain']==d and r['split']==s}),
        responses=sum(r['domain']==d and r['split']==s for r in selected),
        tokens=sum(r['response_tokens'] for r in selected if r['domain']==d and r['split']==s))
        for s in ('train','validation')} for d in DOMAINS}
    plan=copy.deepcopy(pp)
    for key in ('artifact_sha256','reused_extraction','smoke_stage','repair_reason','token_quotas','requested_token_quotas',
                'quota_reallocations','quota_completion_fraction','actual_tokens_by_bucket'):plan.pop(key,None)
    plan.update(code_snapshot=str(snapshot),large_storage=str(work),counts=counts,extraction_shards=128,
        per_domain_conversation_budget=budget,budget_includes_validation=True,source_pool_scope='full pinned thinking subsets',
        source_manifest=str(data/'manifest.json'),source_manifest_sha256=sha256(data/'manifest.json'),
        evaluation_name='canary_local',
        comparison_study=str(root/'results/canary_local'),
        evaluation_calibration='independent score quantile plus at most3 verification passes on10 prompts',
        training_storage='bounded shuffled buffers of complete extracted records; no full feature tensor in RAM',
        shuffle_buffer_states=1_048_576,reused_label_responses=reused,
        validation_split='same stable question hash80/20; full-pool random question sample; all turns grouped')
    files=[data/'manifest.json',parent/'plan.json']
    files += [p for folder in (snapshot,work/'input') for p in folder.rglob('*') if p.is_file()]
    plan['artifact_sha256']={str(p):sha256(p) for p in files}
    atomic_json(study/'plan.json',plan)
    atomic_json(study/'data_summary.json',dict(counts=counts,pools=pools,audit=dict(audit),
        selected_responses=len(selected),train_groups=len(train_groups),validation_groups=len(val_groups),
        reused_label_responses=reused,shard_prefill_tokens=loads,
        overlap_check='all MATH500, HumanEval, IFEval and both GSM8K splits; normalized exact and 5gram Jaccard>=.8'))
    print(json.dumps(dict(event='expanded_prepared',study=str(study),counts=counts,pools=pools)),flush=True)
    return study


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();prepare(a.root)
