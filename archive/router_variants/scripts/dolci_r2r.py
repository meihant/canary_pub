"""Pinned Dolci 10% source-stratified, 512-state-per-conversation R2R study."""
from portable_paths import portable_text
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import heapq
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import time
import urllib.request

from comb_jellies.data import read_jsonl, sha256
from comb_jellies.dolci_sampling import priority, quota, sample_positions, encode_conversation
from scripts.run_comb_jellies_persistent import atomic_json

NAME = 'canary_local'
REVISION = '72ec0fe32428bada1ec686a9168a0681eecd2094'
REPO = 'allenai/Dolci-Think-SFT-7B'
WORK = Path(portable_text('__CANARY_WORK__'))


def log(event, **kw):
    print(json.dumps(dict(event=event, **kw), ensure_ascii=False), flush=True)


def download(plan):
    dest = Path(plan['dataset_directory'])
    dest.mkdir(parents=True, exist_ok=True)
    files = ['README.md'] + [f'data/train-{i:05d}-of-00156.parquet' for i in range(156)]
    def fetch(name):
        path = dest / name
        receipt = path.with_suffix(path.suffix + '.download.json')
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}'
        if path.exists() and receipt.exists():
            rec = json.loads(receipt.read_text())
            if rec['url'] == url and path.stat().st_size == rec['bytes']:
                return rec
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(6):
            try:
                digest = hashlib.sha256(); size = 0
                temp = path.with_suffix(path.suffix + '.partial')
                with urllib.request.urlopen(url, timeout=180) as response, temp.open('wb') as out:
                    while chunk := response.read(4 * 1024 * 1024):
                        out.write(chunk); digest.update(chunk); size += len(chunk)
                temp.replace(path)
                rec = dict(path=str(path), url=url, sha256=digest.hexdigest(), bytes=size)
                atomic_json(receipt, rec)
                log('source_downloaded', file=name, bytes=size)
                return rec
            except Exception:
                if attempt == 5: raise
                time.sleep(5 * (attempt + 1))
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch, files))
    atomic_json(dest / 'manifest.json', dict(repo=REPO, revision=REVISION, files=records))
    return dest


def prepare(study, request):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from scripts.prepare_smoltalk_expanded import heldout_checker
    from scripts.prepare_smoltalk_r2r import fingerprint
    if (study / 'plan.json').exists():
        from scripts.gsm8k_official_baselines import verify
        verify(study); return
    data = download(request)
    db = sqlite3.connect(data / 'source_index.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS rows (file TEXT, row INTEGER, source TEXT, priority TEXT, PRIMARY KEY(file,row))')
    db.execute('CREATE TABLE IF NOT EXISTS completed (file TEXT PRIMARY KEY)')
    paths = sorted((data / 'data').glob('*.parquet'))
    for path in paths:
        if db.execute('SELECT 1 FROM completed WHERE file=?', (path.name,)).fetchone(): continue
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=['id','dataset_source']):
            entries = []
            for i, row in enumerate(batch.to_pylist()):
                key = f'{path.name}:{offset+i}:{row["id"]}'
                entries.append((path.name, offset+i, row['dataset_source'], priority(key)))
            db.executemany('INSERT OR REPLACE INTO rows VALUES (?,?,?,?)', entries)
            offset += batch.num_rows
        db.execute('INSERT INTO completed VALUES (?)', (path.name,)); db.commit()
        log('source_indexed', file=path.name, rows=offset)
    db.execute('CREATE INDEX IF NOT EXISTS source_priority ON rows(source,priority)')
    db.execute('DROP TABLE IF EXISTS selected')
    db.execute('CREATE TABLE selected (file TEXT,row INTEGER,source TEXT,PRIMARY KEY(file,row))')
    source_counts = dict(db.execute('SELECT source,COUNT(*) FROM rows GROUP BY source'))
    for source, count in source_counts.items():
        db.execute('INSERT INTO selected SELECT file,row,source FROM rows WHERE source=? ORDER BY priority LIMIT ?',
                   (source, quota(count)))
    db.commit()
    log('stratified_selection', total=sum(source_counts.values()), selected=sum(map(quota,source_counts.values())), sources=source_counts)
    root = Path(request['workspace_root'])
    tokenizer = AutoTokenizer.from_pretrained(request['contract']['decoder']['small'], local_files_only=True)
    overlaps = heldout_checker(root)
    work = Path(request['large_storage'])
    inputs = work / 'input'; inputs.mkdir(parents=True, exist_ok=True)
    # Temporary outputs become visible only after a complete preparation pass.
    handles = {s: (inputs / f'{s}.jsonl.partial').open('w') for s in ('train','validation')}
    shards = [(inputs / f'extract-{i:02d}.jsonl.partial').open('w') for i in range(request['extraction_shards'])]
    loads = [(0, i) for i in range(len(shards))]; heapq.heapify(loads)
    audit = Counter(); counts = {}; smoke = {}; seen = set(); seen_groups = {'train':set(), 'validation':set()}
    scanned = accepted = 0
    try:
        for path in paths:
            wanted = dict(db.execute('SELECT row,source FROM selected WHERE file=?', (path.name,)))
            if not wanted: continue
            offset = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                indices = [i for i in wanted if offset <= i < offset + batch.num_rows]
                if indices:
                    records = batch.to_pylist()
                    for idx in indices:
                        row = records[idx-offset]; source = wanted[idx]; scanned += 1
                        messages = row['messages']
                        users = [m['content'] for m in messages if m['role'] == 'user' and isinstance(m['content'],str)]
                        if not users: audit['no_user'] += 1; continue
                        reason = next((r for text in users if (r := overlaps(text))), None)
                        if reason: audit[reason] += 1; continue
                        # Identical conversations are dropped. Different answers to the
                        # same first question remain, but always share their split.
                        content_hash = hashlib.sha256(json.dumps(messages,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                        if content_hash in seen: audit['duplicate_conversation'] += 1; continue
                        try: ids, eligible, encoding = encode_conversation(tokenizer,messages,request['contract']['decoder']['context_window'])
                        except ValueError as exc: audit[str(exc)] += 1; continue
                        if not eligible: audit['no_assistant_position_in_context'] += 1; continue
                        key = priority(f'{REVISION}:{path.name}:{idx}:{row["id"]}', namespace='record')[:32]
                        positions = sample_positions(eligible,key,request['positions_per_sample'],request['seed'])
                        group = fingerprint(users[0]); split = 'validation' if int(group,16) % 5 == 0 else 'train'
                        brief = dict(id=key,group_id=group,split=split,domain=source,source=source,
                            source_id=row['id'],source_file=path.name,source_row=idx,
                            response_tokens=len(positions),eligible_states=len(eligible),
                            teacher_tokens=positions[-1],context_tokens=len(ids),truncated=encoding['truncated'])
                        full = dict(record=brief,input_ids=ids,positions=positions,encoding=encoding)
                        handles[split].write(json.dumps(brief,ensure_ascii=False)+'\n')
                        load, shard = heapq.heappop(loads)
                        shards[shard].write(json.dumps(full,ensure_ascii=False)+'\n')
                        heapq.heappush(loads,(load+positions[-1],shard))
                        stats = counts.setdefault(source,dict(train=0,validation=0,train_states=0,validation_states=0))
                        stats[split] += 1; stats[split+'_states'] += len(positions)
                        bucket=(source,split)
                        if bucket not in smoke or brief['teacher_tokens'] < smoke[bucket]['record']['teacher_tokens']:
                            smoke[bucket] = full
                        seen.add(content_hash);seen_groups[split].add(group);accepted += 1
                        audit['truncated_kept'] += int(encoding['truncated'])
                        audit['shorter_than_512_kept'] += int(len(positions)<request['positions_per_sample'])
                offset += batch.num_rows
            log('prepared_file',file=path.name,scanned=scanned,accepted=accepted,audit=dict(audit))
    finally:
        for handle in list(handles.values()) + shards: handle.close()
    db.close()
    assert accepted and seen_groups['train'] and seen_groups['validation']
    assert not seen_groups['train'] & seen_groups['validation']
    for path in inputs.glob('*.jsonl.partial'): path.replace(path.with_suffix(''))
    # Several short source/split examples plus a long-context example.
    smoke_rows=sorted(smoke.values(),key=lambda r:r['record']['teacher_tokens'])[:6]
    smoke_rows += [max(smoke.values(),key=lambda r:r['record']['teacher_tokens'])]
    unique={r['record']['id']:r for r in smoke_rows}
    with (inputs/'smoke.jsonl').open('w') as out:
        for row in unique.values(): out.write(json.dumps(row,ensure_ascii=False)+'\n')
    summary=dict(source_rows=source_counts,requested_per_source={k:quota(v) for k,v in source_counts.items()},
        selected_before_filter=sum(map(quota,source_counts.values())),retained=accepted,counts=counts,
        audit=dict(audit),train_groups=len(seen_groups['train']),validation_groups=len(seen_groups['validation']),
        total_states=sum(v['train_states']+v['validation_states'] for v in counts.values()),
        shard_prefill_tokens={str(i):load for load,i in loads},
        filtering='10% exact per source before prompt-overlap, exact-conversation deduplication and format filters; no replacement')
    atomic_json(study/'data_summary.json',summary)
    plan=dict(request,counts=counts,metric_groups=sorted(counts),source_manifest=str(data/'manifest.json'))
    frozen=[study/'request.json',study/'data_summary.json',data/'manifest.json']
    frozen += list(inputs.glob('*.jsonl'))
    frozen += [p for p in Path(plan['code_snapshot']).rglob('*') if p.is_file()]
    plan['artifact_sha256']={str(p):sha256(p) for p in frozen}
    atomic_json(study/'plan.json',plan)
    log('preparation_complete',**summary)


def extract(study, plan, index=0, smoke=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from comb_jellies.attention import configure_sdpa
    from comb_jellies.dolci_sampling import selected_features
    from scripts.entropy_disagreement_study import torch_save
    from comb_jellies.r2r_disagreement_head import R2RDisagreementHead
    torch.set_num_threads(8);configure_sdpa()
    path=study/'input'/('smoke.jsonl' if smoke else f'extract-{index:02d}.jsonl')
    folder=study/'artifacts'/('smoke_labels' if smoke else 'labels')
    decoder=plan['contract']['decoder'];models=None
    started=time.monotonic();stats=Counter()
    for full in read_jsonl(path):
        row=full['record'];dest=folder/row['split']/f'{row["id"]}.pt'
        digest=hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if dest.exists() and dest.with_suffix('.json').exists():
            meta=json.loads(dest.with_suffix('.json').read_text())
            assert meta['contract']==plan['contract'] and meta['source_row_sha256']==digest
        else:
            if models is None:
                tokenizers=[AutoTokenizer.from_pretrained(decoder[k],local_files_only=True) for k in ('small','large')]
                assert tokenizers[0].get_vocab()==tokenizers[1].get_vocab()
                models=[AutoModelForCausalLM.from_pretrained(decoder[k],torch_dtype=torch.bfloat16,
                    local_files_only=True,attn_implementation='sdpa').cuda().eval().requires_grad_(False) for k in ('small','large')]
            start=time.monotonic();ids=full['input_ids'];positions=full['positions']
            features,small=selected_features(models[0],ids,positions,chunk_size=plan['extraction_chunk'])
            _,large=selected_features(models[1],ids,positions,chunk_size=plan['extraction_chunk'],with_features=False)
            assert features.shape==(row['response_tokens'],plan['feature_dim']) and torch.isfinite(features).all()
            if smoke:
                # Independent CausalLM path for alignment and sparse-head parity.
                for model,candidates in zip(models,(small,large)):
                    for j in sorted({0,len(positions)//2,len(positions)-1}):
                        t=positions[j]
                        with torch.inference_mode():
                            out=model(torch.tensor([ids[:t]],device='cuda'),logits_to_keep=1)
                            scores=out.logits[0,-1]
                            expected=int(scores.argmax());actual=int(candidates[j])
                            # BF16 can produce an exact top-logit tie. Either tied
                            # candidate satisfies greedy decoding; a lower score
                            # still fails. Do not broaden this to near ties.
                            assert scores[actual] == scores[expected], (row['id'],t,expected,actual,
                                float(scores[expected]),float(scores[actual]))
                            if expected != actual:
                                log('smoke_exact_top_tie',id=row['id'],position=t,
                                    reference=expected,cached=actual,logit=float(scores[actual]))
                            del out,scores
            meta=dict(**row,contract=plan['contract'],source_row_sha256=digest,states=len(positions),
                disagreements=int((small!=large).sum()),seconds=time.monotonic()-start,
                source_positions_sha256=hashlib.sha256(json.dumps(positions).encode()).hexdigest())
            torch_save(dest,dict(**meta,features=features,disagree=small!=large,
                small_candidates=small,large_candidates=large,positions=positions))
            atomic_json(dest.with_suffix('.json'),meta)
            log('features',id=row['id'],states=len(positions),teacher_tokens=row['teacher_tokens'],seconds=meta['seconds'])
        stats['samples']+=1;stats['states']+=meta['states'];stats['disagreements']+=meta['disagreements']
    if smoke:
        # Verify classifier optimization and checkpoint round-trip on extracted data.
        from comb_jellies.r2r_disagreement_head import save,load
        xs=[];ys=[]
        for full in read_jsonl(path):
            row=full['record'];item=torch.load(folder/row['split']/f'{row["id"]}.pt',weights_only=True)
            xs.append(item['features']);ys.append(item['disagree'].float())
        x=torch.cat(xs).cuda();y=torch.cat(ys).cuda()
        head=R2RDisagreementHead(projection_dim=plan['projection_dim'],widths=plan['widths']).cuda()
        before=[p.detach().clone() for p in head.parameters()]
        opt=torch.optim.AdamW(head.parameters(),lr=1e-4)
        for _ in range(2):
            opt.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(head(x),y)
            assert torch.isfinite(loss);loss.backward();opt.step()
        assert any(not torch.equal(a,b) for a,b in zip(before,head.parameters()))
        checkpoint=study/'artifacts/smoke_head.pt';save(checkpoint,head,dict(diagnostic_only=True))
        other,_=load(checkpoint,'cuda')
        with torch.inference_mode():torch.testing.assert_close(head(x),other(x))
    atomic_json(study/('smoke.json' if smoke else f'extraction/shard-{index:02d}.json'),
        dict(status='passed' if smoke else 'complete',**stats,seconds=time.monotonic()-started))


def report(study,plan):
    from scripts.train_r2r_streaming import select
    select(study,plan)
    result=json.loads((study/'training_complete.json').read_text())
    summary=json.loads((study/'data_summary.json').read_text())
    selected=result['selected']
    lines=['# Dolci 10% / 512-state R2R','',f"Selected: LR={selected['learning_rate']}, steps={selected['step']}",'',
        '| Source | Agreement F1 | Disagreement F1 | Macro-F1 | Selected fraction |',
        '|---|---:|---:|---:|---:|']
    for source,value in [('ALL',selected['validation'])]+list(selected['per_domain'].items()):
        m=value['at_budget']
        lines.append('| '+source+' | '+' | '.join(f'{100*m[k]:.2f}%' for k in ('agree_f1','disagree_f1','macro_f1','selection_fraction'))+' |')
    lines += ['', 'Thresholds and checkpoint selection use internal question-heldout validation only.',
              'These are disagreement classification metrics, not final-answer accuracy.']
    (study/'report.md').write_text('\n'.join(lines)+'\n')
    atomic_json(study/'report.json',dict(status='complete',data=summary,training=result))


def initialize(root):
    root=root.resolve();study=root/'results'/NAME;work=WORK/'training'/NAME
    if (study/'request.json').exists():return study
    work.mkdir(parents=True,exist_ok=True);study.mkdir(parents=True,exist_ok=True)
    (work/'input').mkdir(exist_ok=True);(work/'logs').mkdir(exist_ok=True)
    for name,target in [('artifacts',work),('input',work/'input')]:
        if not (study/name).exists():(study/name).symlink_to(target,target_is_directory=True)
    snapshot=WORK/'code_snapshots'/NAME
    for folder in ('comb_jellies','scripts','tests'):
        for src in (root/folder).rglob('*'):
            if src.is_file() and src.suffix in ('.py','.sh','.slurm'):
                dest=snapshot/src.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
    (study/'code_snapshot').symlink_to(snapshot,target_is_directory=True)
    decoder=dict(small=portable_text('__CANARY_MODEL_ROOT__/Qwen3-0.6B'),
        large=portable_text('__CANARY_MODEL_ROOT__/Qwen3-8B'),context_window=32768,
        max_new_tokens=None,dtype='bfloat16',token_temperature=0.0)
    request=dict(name=NAME,workspace_root=str(root),code_snapshot=str(snapshot),large_storage=str(work),
        dataset_directory=str(WORK/'datasets/dolci_think_sft7b_72ec0fe'),repo=REPO,revision=REVISION,
        seed=42,sample_fraction=.1,stratification='dataset_source; nearest integer 10% per source before filtering',
        positions_per_sample=512,position_sampling='uniform without replacement across all eligible assistant positions in one source row; short rows use all',
        validation_split='stable first-user question hash80/20; all source variants and turns of a question share split',
        budget_includes_validation=True,context_overflow='keep only positions within first32768 tokens; report truncation',
        contract=dict(decoder=decoder,feature_version='small_last_hidden_top100_logits_candidate_embedding_v1',
            label='argmaxSLM(prefix)!=argmaxLLM(prefix);1=disagreement',
            prefix='native Qwen ChatML; preserve supplied content and reasoning in every turn; no generation',
            supervision='random max512 assistant-content/EOS prediction positions per source row; mask other tokens'),
        feature_dim=2148,projection_dim=256,widths=[1024,512],extraction_chunk=256,extraction_shards=512,
        train_from_scratch=True,learning_rates=[3e-5,1e-4,3e-4],training_steps=[1000,3000,10000],
        optimization_batch=65536,weight_decay=.0001,shuffle_buffer_states=1048576,
        natural_class_ratio=True,class_resampling=False,selection_metric='aggregate',
        checkpoint_selection='aggregate question-heldout validation MacroF1 at15percent state-selection budget; fixed0.5 and per-source also reported',
        mcts_remains_paused=True,test_used_for_selection=False)
    atomic_json(study/'request.json',request)
    return study


def submit(study):
    request=json.loads((study/'request.json').read_text());snapshot=Path(request['code_snapshot'])
    receipt=study/'jobs.json';jobs=json.loads(receipt.read_text()) if receipt.exists() else {}
    logs=Path(request['large_storage'])/'logs'
    def job(stage,dep=None,array=None,cpu=False):
        if stage in jobs:return jobs[stage]
        cmd=['sbatch','--parsable','--account=local','--partition='+('small' if cpu else 'accel'),
            '--cpus-per-task=8','--mem='+('64G' if cpu else ('128G' if stage in ('normalize','train') else '80G')),
            '--time='+('12:00:00' if cpu else '48:00:00'),'--job-name=cj-dolci-'+stage,
            f'--output={logs}/{stage}-%A_%a.out',f'--error={logs}/{stage}-%A_%a.err']
        if not cpu:cmd+=['--gpus=1']
        if dep:cmd+=['--dependency=afterok:'+dep,'--kill-on-invalid-dep=yes']
        if array:cmd+=['--array='+array]
        cmd += [str(snapshot/'scripts/dolci_r2r_stage.sh'),stage,str(study),str(snapshot)]
        jobs[stage]=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        atomic_json(receipt,jobs);log('submitted',stage=stage,job=jobs[stage]);return jobs[stage]
    prep=job('prepare',cpu=True)
    smoke=job('smoke',prep)
    extract_id=job('extract',smoke,f'0-{request["extraction_shards"]-1}%8')
    normalize=job('normalize',extract_id)
    train=job('train',normalize,'0-2%3')
    job('report',train,cpu=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['launch','prepare','smoke','extract','normalize','train','report'])
    p.add_argument('--study',type=Path);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--index',type=int,default=0)
    args=p.parse_args()
    if args.stage=='launch':submit(initialize(args.root))
    else:
        study=args.study.resolve()
        if args.stage=='prepare':prepare(study,json.loads((study/'request.json').read_text()))
        else:
            # Inputs are large; preparation freezes their hashes. Extract workers
            # verify their own shard, rather than rereading ALL shards 512 times.
            plan=json.loads((study/'plan.json').read_text())
            for path,digest in plan['artifact_sha256'].items():
                if '/input/' not in path and sha256(Path(path))!=digest:raise ValueError(f'Changed artifact: {path}')
            if args.stage in ('smoke','extract'):
                inp=study/'input'/('smoke.jsonl' if args.stage=='smoke' else f'extract-{args.index:02d}.jsonl')
                assert sha256(inp)==plan['artifact_sha256'][str(inp.resolve())]
                extract(study,plan,args.index,args.stage=='smoke')
            elif args.stage=='normalize':
                from scripts.train_r2r_streaming import normalize
                normalize(study,plan)
            elif args.stage=='train':
                from scripts.train_r2r_streaming import fit
                fit(study,plan,args.index)
            else:report(study,plan)
