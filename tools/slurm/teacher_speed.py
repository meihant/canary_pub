"""Benchmark or resume a frozen teacher study without changing its feature identity.

The original pinned train.py still validates inputs, models, caches and labels.
Only its teacher extraction function is replaced in memory; its SLM path and
source files stay unchanged. A successful GPU parity receipt is required to run.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.canary.teacher_fast import extract_teacher
from tools.canary.release_io import atomic_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def legacy(study, code):
    # Exact source binding remains checked by the original verifier, before any
    # runtime substitution. Restrict compatibility to the audited old layout.
    sys.path.insert(0, str(code/'train'))
    import train
    from scripts import model_pair
    plan = train.verify(study)
    if digest(code/'train/code/scripts/model_pair.py') != '046f2955ebfa4d6fbafcfce46c609cbcf356baf3ccb998dbb0f6342c4ff38e85':
        raise ValueError('Unsupported frozen extraction source')
    return train, model_pair, plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--frozen-code', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--benchmark', action='store_true')
    p.add_argument('--worker', action='store_true')
    p.add_argument('--workers', type=int, default=2)
    a = p.parse_args()
    train, pair, plan = legacy(a.study, a.frozen_code)
    binding = dict(plan_sha256=digest(a.study/'plan.json'),
                   implementation_sha256=digest(Path(__file__).resolve().parents[1]/'canary/teacher_fast.py'))
    if a.benchmark:
        import torch
        from scripts.slm_cache import get_features, model_identity
        import transformers
        identity = model_identity(plan, dict(torch=str(torch.__version__), transformers=str(transformers.__version__), cuda=torch.version.cuda))
        pin = plan['model_pins']['llm']
        for name, expected in pin['files'].items():
            if train.sha256(Path(pin['path'])/name) != expected:
                raise ValueError('Model artifact changed')
        model = pair.load_model(pin['path'], pin['revision'], 'cuda:0')
        # Fixed actual records nearest five lengths, including the longest shard.
        rows = []
        for shard in (0,259):
            rows.extend(train.read_jsonl(a.study/f'input/extract-train-{shard:03d}.jsonl'))
        selected = []
        for target in (512,2048,8192,16384,32768):
            row = min(rows, key=lambda r:abs(len(r['input_ids'])-target))
            if row not in selected:selected.append(row)
        results=[]
        for row in selected:
            start=time.monotonic()
            small, hit = get_features(plan['slm_feature_cache'],identity,row['input_ids'],row['positions'],plan['feature_dim'],lambda: (_ for _ in ()).throw(ValueError('Missing shared feature')))
            io=time.monotonic()-start
            args=(model,row['input_ids'],row['positions'],plan['extraction_chunk'],plan['top_k'],small['candidates'])
            # Warm both paths, then alternate order to limit clock/cache bias.
            pair.extract_states(*args);extract_teacher(*args)
            timings={'original':[],'fast':[]}; exact=True
            for repeat in range(2):
                outputs={}
                for name,fn in ([('original',pair.extract_states),('fast',extract_teacher)] if repeat==0 else [('fast',extract_teacher),('original',pair.extract_states)]):
                    torch.cuda.synchronize();start=time.monotonic()
                    outputs[name]=fn(*args)
                    torch.cuda.synchronize();timings[name].append(time.monotonic()-start)
                exact &= all(torch.equal(outputs['original'][key],outputs['fast'][key]) for key in ('candidates','margin'))
            result=dict(id=row['record']['id'],tokens=len(row['input_ids']),states=len(row['positions']),io_seconds=io,seconds=timings,exact=exact)
            results.append(result);print(json.dumps(result),flush=True)
            atomic_json(a.receipt,dict(**binding,status='running',results=results))
            if not exact:raise ValueError('Teacher candidate or margin parity failed')
        speedup=sum(sum(r['seconds']['original']) for r in results)/sum(sum(r['seconds']['fast']) for r in results)
        if speedup<=1:raise ValueError('No measured speed improvement')
        atomic_json(a.receipt,dict(**binding,status='passed',results=results,speedup=speedup))
        return
    receipt=json.loads(a.receipt.read_text())
    if receipt.get('status')!='passed' or any(receipt.get(k)!=v for k,v in binding.items()):
        raise ValueError('Missing matching actual GPU parity and performance pass')
    if a.worker:
        original=pair.extract_states
        def extraction(model,ids,positions,chunk,top_k,candidates=None):
            return original(model,ids,positions,chunk,top_k) if candidates is None else extract_teacher(model,ids,positions,chunk,top_k,candidates)
        pair.extract_states=extraction
        import feature_pool
        sys.argv=[str(a.frozen_code/'train/feature_pool.py'),'--study',str(a.study),'--mode','teacher','--worker']
        feature_pool.main()
        return
    import torch
    from scripts.dynamic_queue import complete
    devices=os.environ.get('CUDA_VISIBLE_DEVICES',','.join(map(str,range(torch.cuda.device_count())))).split(',')
    if a.workers<1 or len(devices)<a.workers:raise ValueError('Insufficient GPUs')
    tasks=json.loads((a.study/'queue_teacher/tasks.json').read_text())
    processes=[]
    try:
        for device in devices[:a.workers]:
            processes.append(subprocess.Popen([sys.executable,'-P','-u',__file__,'--study',str(a.study),'--frozen-code',str(a.frozen_code),'--receipt',str(a.receipt),'--worker'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device)))
        codes=[proc.wait() for proc in processes]
        if any(codes) or not complete(a.study/'queue_teacher',tasks):raise RuntimeError('Incomplete teacher pool')
        atomic_json(a.study/'queue_teacher/passed.json',dict(status='complete',tasks=len(tasks),workers=a.workers,mode='teacher',acceleration=binding))
    finally:
        for proc in processes:
            if proc.poll() is None:proc.terminate()
        for proc in processes:proc.wait()


if __name__=='__main__':main()
