"""Resumable shared queue for all remaining one-token interventions.

One claim owns 32 adjacent positions from a question. Claims are never stolen
from a live worker. A fresh allocation inventories atomic output files before
rebuilding its queue, so crashed leases cannot duplicate persisted results.
"""
import argparse
import collections
import concurrent.futures
import contextlib
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import uuid

from common import ROOT,load,save,digest,file_hash,samples,question

HERE=ROOT/'dynamic_scheduler_20261120'
VERSION='shared_queue_32_adaptive_admission_v1'
BLOCK=32

def read_chunk(path):
    path=Path(path);cache=HERE/'inventory_cache'/(hashlib.sha256(str(path).encode()).hexdigest()+'.json')
    st=path.stat();signature=[st.st_size,st.st_mtime_ns]
    if cache.exists():
        previous=load(cache)
        if previous['signature']==signature:return previous
    sample={s['id']:s for s in samples()};ids=[];stats=collections.defaultdict(lambda:[0,0])
    with gzip.open(path,'rt') as f:
        for line in f:
            r=json.loads(line);qid=r['question_id'];pos=r['position']
            assert r['request_id']==qid+':'+str(pos)
            assert r['source_sha256']==sample[qid]['source_sha256']
            assert len(r['continuation_token_ids'])==r['continuation_tokens']
            ids.append(r['request_id'])
            key=qid+':'+str(min(4,pos*5//sample[qid]['slm_tokens']))
            stats[key][0]+=1;stats[key][1]+=r['continuation_tokens']
    assert len(ids)==len(set(ids)),str(path)
    result=dict(path=str(path),signature=signature,sha256=file_hash(path),ids=ids,stats=dict(stats))
    assert [path.stat().st_size,path.stat().st_mtime_ns]==signature
    save(cache,result)
    return result

def inventory():
    HERE.mkdir(exist_ok=True);files=sorted((ROOT/'rollouts').glob('rank-*/*.jsonl.gz'))
    seen=set();stats=collections.defaultdict(lambda:[0,0]);chunks=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for i,item in enumerate(pool.map(read_chunk,map(str,files))):
            assert not seen.intersection(item['ids']),'Duplicate persisted request IDs'
            seen.update(item['ids']);chunks.append({k:v for k,v in item.items() if k not in ('ids','stats')})
            for key,(n,tokens) in item['stats'].items():stats[key][0]+=n;stats[key][1]+=tokens
            if i%100==0:print('DYNAMIC_INVENTORY',i+1,len(files),len(seen),flush=True)
    result=dict(completed_ids=sorted(seen),completed=len(seen),chunks=chunks,token_statistics=dict(stats),created_unix=time.time())
    save(HERE/'inventory.json',result)
    return result

def make_blocks(points,done,lengths,statistics,block_size=BLOCK):
    expected={};blocks=[]
    for qid,ds in sorted(points.items()):
        pending=[]
        for row in sorted(ds,key=lambda r:r['position']):
            rid=qid+':'+str(row['position']);assert rid not in expected
            expected[rid]=row
            if rid not in done:pending.append(dict(row,question_id=qid,request_id=rid))
        for start in range(0,len(pending),block_size):
            batch=pending[start:start+block_size];cost=0.
            for row in batch:
                p=row['position'];stat=statistics.get(qid+':'+str(min(4,p*5//lengths[qid])))
                continuation=stat[1]/stat[0] if stat and stat[0]>=16 else max(1,lengths[qid]-p-1)
                # Long outputs and long contexts are scheduled first; measured
                # continuation lengths only guide scheduling, never selection.
                cost+=max(1,continuation)*(1+(p+continuation/2)/32768)
            blocks.append(dict(question_id=qid,rows=batch,estimated_cost=cost))
    assert done<=set(expected),'Saved outputs contain unexpected request IDs'
    blocks.sort(key=lambda b:(-b['estimated_cost'],b['question_id'],b['rows'][0]['position']))
    for i,b in enumerate(blocks):b['id']=str(i)
    assert sum(len(b['rows']) for b in blocks)+len(done)==len(expected)
    return blocks,expected

def prepare():
    checked=load(HERE/'preflight.json');assert checked['passed']
    for name,sha in checked['checksums'].items():assert file_hash(ROOT/name)==sha
    inv=inventory();done=set(inv['completed_ids']);ss=samples()
    points={s['id']:load(question(s['id'])/'disagreements.json') for s in ss}
    lengths={s['id']:s['slm_tokens'] for s in ss}
    blocks,expected=make_blocks(points,done,lengths,inv['token_statistics'])
    if (HERE/'queue.json').exists():
        old=load(HERE/'queue.json');archive=HERE/'attempts'/old['epoch'];archive.mkdir(parents=True,exist_ok=True)
        for name in ['queue.json','manifest.json','blocks.json']:
            if (HERE/name).exists():shutil.copyfile(HERE/name,archive/name)
    epoch=uuid.uuid4().hex[:12]
    save(HERE/'blocks.json',blocks)
    manifest=dict(version=VERSION,epoch=epoch,job_id=os.getenv('SLURM_JOB_ID'),expected_records=len(expected),
        reused_records=len(done),remaining_records=len(expected)-len(done),blocks=len(blocks),block_size=BLOCK,
        blocks_sha256=file_hash(HERE/'blocks.json'),inventory_sha256=file_hash(HERE/'inventory.json'),
        decoder=load(ROOT/'protocol.json')['decoding'] if 'decoding' in load(ROOT/'protocol.json') else 'Unchanged worker.engine and sampling parameters.',
        batch_cap=512,admission='Start at 128; adapt 64..512 to actual running/waiting requests; cap new admission at 128 near queue exhaustion.',
        ordering='Highest estimated continuation/context cost first; 32 adjacent positions per question preserve prefix locality.',
        saved_outputs='Immutable. All previously committed request IDs are excluded globally.',
        numerical_note='Greedy decoding settings are unchanged; different batch composition can change floating-point tie behavior.',created_unix=time.time())
    save(HERE/'manifest.json',manifest)
    save(HERE/'queue.json',dict(epoch=epoch,pending=[b['id'] for b in blocks],claimed={},completed=[],workers={}))
    shutil.copyfile(HERE/'inventory.json',HERE/('baseline-'+epoch+'.json'))
    print('DYNAMIC_PREPARED',json.dumps(manifest),flush=True)

class Queue:
    def __init__(self,folder,epoch,blocks):
        self.folder=Path(folder);self.epoch=epoch;self.blocks={b['id']:b for b in blocks}

    @contextlib.contextmanager
    def transaction(self):
        with (self.folder/'queue.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:
                state=load(self.folder/'queue.json');assert state['epoch']==self.epoch
                yield state
                save(self.folder/'queue.json',state)
            finally:fcntl.flock(lock,fcntl.LOCK_UN)

    def claim(self,worker,room):
        with self.transaction() as s:
            if not s['pending']:return None,0
            bid=s['pending'][0];b=self.blocks[bid]
            if len(b['rows'])>room:return None,sum(len(self.blocks[i]['rows']) for i in s['pending'])
            s['pending'].pop(0);assert bid not in s['claimed'] and bid not in s['completed']
            s['claimed'][bid]=dict(worker=worker,claimed_unix=time.time())
            return b,sum(len(self.blocks[i]['rows']) for i in s['pending'])

    def commit(self,worker,bids):
        if not bids:return
        with self.transaction() as s:
            for bid in bids:
                assert s['claimed'][bid]['worker']==worker
                del s['claimed'][bid];s['completed'].append(bid)

    def status(self):
        # Atomic replacement makes a read-only status snapshot safe without a write.
        s=load(self.folder/'queue.json');assert s['epoch']==self.epoch
        return dict(pending_blocks=len(s['pending']),claimed_blocks=len(s['claimed']),completed_blocks=len(s['completed']),
            complete=not s['pending'] and not s['claimed'])

def atomic_chunk(path,records):
    assert records and not path.exists()
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    with gzip.open(temp,'wt',compresslevel=3) as f:
        for record in records:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    temp.replace(path)

def run(rank):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from worker import engine,prompt_ids,engine_metrics,MAX_CONTEXT
    from sentences import extract_pair,judge_input
    manifest=load(HERE/'manifest.json');assert manifest['version']==VERSION
    assert file_hash(HERE/'blocks.json')==manifest['blocks_sha256']
    blocks=load(HERE/'blocks.json');queue=Queue(HERE,manifest['epoch'],blocks)
    identity=os.environ.get('SLURM_JOB_ID','local')+':'+str(rank)
    cfg=load(ROOT/'protocol.json');llm=engine(cfg['slm'],512);eng=llm.llm_engine;tok=llm.get_tokenizer()
    source_info={s['id']:s for s in samples()};sources={};stop=load(Path(cfg['slm'])/'generation_config.json')['eos_token_id']
    stop=set(stop if isinstance(stop,list) else [stop])
    active={};owned={};persisted=set();buffer=[];part=0;tokens=0;target=128;admission_cap=512
    started=last_flush=last_report=last_adapt=time.monotonic();last_metrics=[];stopping=False
    dest=ROOT/'rollouts'/('rank-dynamic-%d'%rank)

    def interrupted(signum,frame):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)

    def source(qid):
        if qid not in sources:
            p=question(qid)/'source.json';sha=file_hash(p);assert sha==source_info[qid]['source_sha256']
            src=load(p);sources[qid]=dict(source=src,prompt=prompt_ids(tok,src),sha256=sha)
        return sources[qid]

    def flush():
        nonlocal buffer,part,last_flush
        if buffer:
            path=dest/('dynamic-%s-%06d.jsonl.gz'%(manifest['epoch'],part))
            atomic_chunk(path,buffer);persisted.update(r['request_id'] for r in buffer)
            buffer=[];part+=1
        complete=[bid for bid,b in owned.items() if all(r['request_id'] in persisted for r in b['rows'])]
        queue.commit(identity,complete)
        for bid in complete:del owned[bid]
        last_flush=time.monotonic()

    def finish(row,generated,reason,stop_reason):
        nonlocal tokens
        qid=row['question_id'];pos=row['position'];info=source(qid);src=info['source']
        seed=src['slm']['output_token_ids'][:pos]+[row['llm_token']]
        assert len(info['prompt'])+len(seed)+len(generated)<=MAX_CONTEXT
        record=dict(row,continuation_token_ids=generated,continuation_tokens=len(generated),
            finish_reason=reason,stop_reason=stop_reason,source_sha256=info['sha256'],
            full_response=tok.decode(seed+generated,skip_special_tokens=False),continuation_sha256=digest(generated),
            prefix_sha256=digest(info['prompt']+seed),domain=src['domain'],elapsed_seconds=time.monotonic()-started,
            scheduling_version=VERSION,scheduling_epoch=manifest['epoch'],scheduling_worker=identity)
        pair=extract_pair(tok,src,pos,row['llm_token'],generated)
        record.update(sentence_pair=pair,judge_input=judge_input(pair))
        buffer.append(record);tokens+=len(generated)

    def fill():
        nonlocal admission_cap
        while len(active)<min(target,admission_cap) and not stopping:
            block,pending=queue.claim(identity,min(target,admission_cap)-len(active))
            if block is None:break
            owned[block['id']]=block
            if pending<1024:admission_cap=128
            for row in block['rows']:
                qid=row['question_id'];pos=row['position'];info=source(qid);ids=info['source']['slm']['output_token_ids']
                assert ids[pos]==row['slm_token']!=row['llm_token']
                seed=ids[:pos]+[row['llm_token']];budget=MAX_CONTEXT-len(info['prompt'])-len(seed)
                if row['llm_token'] in stop:finish(row,[],'stop',row['llm_token'])
                elif budget==0:finish(row,[],'length',None)
                else:
                    assert budget>0
                    pars=SamplingParams(temperature=0,top_p=1,top_k=-1,repetition_penalty=1,max_tokens=budget,
                        seed=42,detokenize=False,output_kind=RequestOutputKind.FINAL_ONLY,
                        extra_args={'generated_prefix_token_ids':seed})
                    assert row['request_id'] not in active and row['request_id'] not in persisted
                    eng.add_request(row['request_id'],dict(prompt_token_ids=info['prompt']+seed),pars)
                    active[row['request_id']]=row
                if len(buffer)>=32:flush()

    def report():
        info=dict(epoch=manifest['epoch'],rank=rank,worker=identity,committed=len(persisted),finished=len(persisted)+len(buffer),
            active=len(active),owned_blocks=len(owned),admission_target=min(target,admission_cap),
            new_tokens=tokens,seconds=time.monotonic()-started,updated_unix=time.time(),queue=queue.status())
        save(HERE/('worker-%d.json'%rank),info)
        progress=[]
        for i in range(4):
            p=HERE/('worker-%d.json'%i)
            if p.exists():
                x=load(p)
                if x['epoch']==manifest['epoch']:progress.append(x)
        # Only rank zero writes the common status file; all workers stay alive
        # until the global queue is drained, including initially idle workers.
        if rank==0:
            n=manifest['reused_records']+sum(x['committed'] for x in progress)
            save(HERE/'progress.json',dict(version=VERSION,epoch=manifest['epoch'],completed=n,total=manifest['expected_records'],
                remaining=manifest['expected_records']-n,workers=progress,updated_unix=time.time()))
        print('DYNAMIC_PROGRESS',json.dumps(info),flush=True)

    try:
        while True:
            if stopping:
                flush();report();raise SystemExit(143)
            fill()
            if active:
                for result in eng.step():
                    if result.finished:
                        row=active.pop(result.request_id);out=result.outputs[0]
                        assert result.prompt_token_ids[-1]==row['llm_token']
                        finish(row,list(out.token_ids),out.finish_reason,out.stop_reason)
            else:
                flush()
                if queue.status()['complete']:break
                time.sleep(.5)
            now=time.monotonic()
            if len(buffer)>=32 or now-last_flush>30:flush()
            if now-last_adapt>10:
                metrics,error=engine_metrics(eng);last_metrics=metrics
                running=sum(m['value'] for m in metrics if m['name']=='vllm:num_requests_running')
                waiting=sum(m['value'] for m in metrics if m['name']=='vllm:num_requests_waiting')
                if waiting>0 and running>0:target=max(64,min(512,2*int(running)))
                elif running>0 and len(active)>=target:target=min(512,target*2)
                last_adapt=now
            if now-last_report>30:flush();report();last_report=now
        flush();assert not active and not owned;report()
        save(HERE/('worker-%d-complete.json'%rank),dict(complete=True,epoch=manifest['epoch'],committed=len(persisted),
            new_tokens=tokens,seconds=time.monotonic()-started,rank=rank,metrics=last_metrics))
    finally:
        # Already completed outputs are durable even on controlled cancellation;
        # uncompleted claims are reconstructed from committed files on resume.
        flush()

def validate():
    manifest=load(HERE/'manifest.json');inv=inventory();seen=set(inv['completed_ids'])
    expected={s['id']+':'+str(p['position']) for s in samples() for p in load(question(s['id'])/'disagreements.json')}
    assert seen==expected and len(seen)==manifest['expected_records']
    # Every old chunk remains immutable; its identity is frozen in the manifest's inventory.
    baseline=load(HERE/('baseline-'+manifest['epoch']+'.json'))
    current={c['path']:c['sha256'] for c in inv['chunks']}
    for c in baseline['chunks']:assert current[c['path']]==c['sha256']
    allocation=load(ROOT/'rollout_allocation.json')
    for rank in range(4):
        n=sum(1 for rid in seen if rid.split(':',1)[0] in allocation[str(rank)])
        p=ROOT/('rollout_rank%d_complete.json'%rank)
        if p.exists():assert load(p)['records']==n
        else:save(p,dict(complete=True,records=n,rank=rank,scheduling_version=VERSION,completed_by_multiple_workers=True))
    save(HERE/'complete.json',dict(complete=True,records=len(seen),previous_records=manifest['reused_records'],
        new_records=manifest['remaining_records'],epoch=manifest['epoch'],old_chunks_verified=len(baseline['chunks']),
        total_unique_ids=len(seen),duplicate_ids=0))
    print('DYNAMIC_VALIDATED',len(seen),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['inventory','prepare','run','validate'])
    parser.add_argument('--rank',type=int,default=int(os.environ.get('SLURM_PROCID','0')))
    args=parser.parse_args()
    if args.stage=='run':run(args.rank)
    elif args.stage=='prepare':prepare()
    else:globals()[args.stage]()
