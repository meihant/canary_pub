"""Persistent one-GPU workers dynamically claim the longest remaining shards."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from train import train
from tools.canary.dynamic_queue import claim,complete
from tools.canary.release_io import atomic_json


def tasks_for(study,mode):
    plan=train.verify(study)
    tasks=[]
    for split in (('train',) if plan.get('train_only') else ('train','validation')):
        for shard in range(plan['extraction_shards'] if split=='train' else 1):
            source=study/f'input/extract-{split}-{shard:03d}.jsonl'
            # Prefix attention grows superlinearly: long shards first reduces the tail.
            cost=sum(len(row['input_ids'])**2 for row in train.read_jsonl(source))
            tasks.append(dict(split=split,shard=shard,mode=mode,cost=cost,source_sha256=train.sha256(source),plan_sha256=train.sha256(study/'plan.json')))
    return sorted(tasks,key=lambda x:(-x['cost'],x['split'],x['shard']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True);p.add_argument('--mode',choices=['slm','teacher'],required=True)
    p.add_argument('--workers',type=int,default=1);p.add_argument('--worker',action='store_true')
    a=p.parse_args();queue=a.study/('queue_'+a.mode)
    if a.worker:
        tasks=json.loads((queue/'tasks.json').read_text());session={}
        for task in tasks:
            with claim(queue,task) as finish:
                if finish is None:continue
                print(json.dumps(dict(event='claim',pid=os.getpid(),**task)),flush=True)
                train.extract(SimpleNamespace(study=a.study,split=task['split'],shard=task['shard'],mode=a.mode,
                                              slm_device='cuda:0',llm_device='cuda:0'),session)
                finish()
        return
    tasks=tasks_for(a.study,a.mode);queue.mkdir(exist_ok=True)
    taskfile=queue/'tasks.json'
    if taskfile.exists() and json.loads(taskfile.read_text())!=tasks:raise ValueError('Queue inputs changed')
    atomic_json(taskfile,tasks)
    import torch
    if a.workers<1 or torch.cuda.device_count()<a.workers:raise ValueError('Insufficient visible GPUs')
    devices=os.environ.get('CUDA_VISIBLE_DEVICES',','.join(map(str,range(torch.cuda.device_count())))).split(',')
    processes=[]
    try:
        for device in devices[:a.workers]:
            processes.append(subprocess.Popen([sys.executable,'-P','-u',__file__,'--study',str(a.study),'--mode',a.mode,'--worker'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device)))
        codes=[proc.wait() for proc in processes]
        if any(codes) or not complete(queue,tasks):raise RuntimeError('Incomplete feature pool; inspect worker logs before resuming')
        atomic_json(queue/'passed.json',dict(status='complete',tasks=len(tasks),workers=a.workers,mode=a.mode))
    finally:
        for proc in processes:
            if proc.poll() is None:proc.terminate()
        for proc in processes:proc.wait()


if __name__=='__main__':main()
