"""Reuse the small-model statistics, keeping all teacher metadata pair-specific."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.canary.release_io import atomic_json, object_sha, torch_save
from tools.canary.data import read_jsonl, sha256


def read(path):
    return json.loads(path.read_text())


def compatible(source, target):
    keys = ('slm_feature_cache','feature_dim','extraction_chunk','top_k',
            'artifact_sha256','extraction_shards','code_sha256')
    return (all(source[k]==target[k] for k in keys)
            and source['model_pins']['slm']==target['model_pins']['slm']
            and source['contract']['feature_version']==target['contract']['feature_version'])


def source_statistics(study, target):
    receipt = study/'normalization.json'
    if not receipt.exists():
        return None
    plan = read(study/'plan.json')
    if not compatible(plan,target):
        return None
    recorded = read(receipt)
    path = study/'artifacts/normalization.pt'
    if sha256(path)!=recorded['sha256']:
        raise ValueError('Source normalization changed')
    stats = torch.load(path,map_location='cpu',weights_only=True)
    if (stats['contract']!=plan['contract'] or stats['states']!=recorded['states']
            or stats['scope']!='all training states, no validation states'):
        raise ValueError('Invalid source normalization contract')
    for name in ('mean','std'):
        x = stats[name]
        if x.dtype!=torch.float32 or x.shape!=(target['feature_dim'],) or not torch.isfinite(x).all():
            raise ValueError('Invalid normalization vector')
    if not (stats['std']>0).all():
        raise ValueError('Invalid standard deviation')
    return stats,recorded['sha256'],plan


def count_rows(args):
    source, target, source_contract, target_contract, rows = args
    n = disagreements = 0
    for row in rows:
        if row['split']!='train':
            raise ValueError('Unexpected non-training row')
        records = []
        for study,contract in ((source,source_contract),(target,target_contract)):
            path = study/'artifacts/labels/train'/(row['id']+'.pt')
            data = torch.load(path,map_location='cpu',weights_only=True)
            if data['source_row_sha256']!=object_sha(row) or data['contract']!=contract:
                raise ValueError('Wrong label identity')
            records.append(data)
        left,right = records
        if (left['slm_features']!=right['slm_features'] or
                not torch.equal(left['small_candidates'],right['small_candidates'])):
            raise ValueError('Different shared SLM references or candidates')
        hard = right['disagree']
        if (hard.dtype!=torch.bool or hard.shape!=(row['response_tokens'],)
                or not torch.equal(hard,right['small_candidates']!=right['large_candidates'])):
            raise ValueError('Incorrect target disagreement')
        n += hard.numel()
        disagreements += int(hard.sum())
    return n,disagreements


def reuse(source, target, plan, verified, workers):
    from itertools import islice
    stats,digest,other = verified
    def batches():
        rows = iter(read_jsonl(target/'input/train.jsonl'))
        while batch:=list(islice(rows,256)):
            yield source,target,other['contract'],plan['contract'],batch
    n = disagreements = 0
    with mp.get_context('spawn').Pool(workers) as pool:
        for i,(count,positive) in enumerate(pool.imap(count_rows,batches()),1):
            n += count
            disagreements += positive
            if i%100==0:
                print('Checked training positions',n,flush=True)
    if n!=stats['states']:
        raise ValueError('Source and target population sizes differ')
    return stats['mean'],stats['std'],n,disagreements,digest


def independent(target,plan,trainer):
    """CPU fallback if the smaller teacher has not finished normalization yet."""
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
    sums = torch.zeros(plan['feature_dim'],dtype=torch.float64)
    squares = torch.zeros_like(sums)
    n = disagreements = 0
    for i,row in enumerate(read_jsonl(target/'input/train.jsonl')):
        data = trainer.load_record(target,plan,row)
        for chunk in data['features'].split(8192):
            x = chunk.float()
            sums += x.sum(0,dtype=torch.float64)
            squares += (x*x).sum(0,dtype=torch.float64)
        n += len(data['disagree'])
        disagreements += int(data['disagree'].sum())
        if i%1000==0:
            print('Normalized training positions',n,flush=True)
    mean = sums/n
    return mean.float(),(squares/n-mean.square()).clamp_min(1e-12).sqrt().float(),n,disagreements,None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    a = parser.parse_args()
    source = a.root/'qwen3_06b_8b/study'
    target = a.root/'qwen3_06b_32b/study'
    runtime = read(a.root/'runtime.json')
    sys.path.insert(0,str(Path(runtime['code'])/'train'))
    import train
    from scripts import train_margin
    started = time.monotonic()
    plan = train.verify(target)
    path = target/'artifacts/normalization.pt'
    receipt = target/'normalization.json'
    if receipt.exists():
        if read(receipt)['sha256']!=sha256(path):
            raise ValueError('Existing normalization changed')
        return
    for i in range(plan['extraction_shards']):
        if read(target/f'extraction/shard-{i:02d}.json')['status']!='complete':
            raise ValueError('Incomplete teacher extraction')
    verified = source_statistics(source,plan)
    if verified is None:
        print('Source not ready or inputs differ. Computing independently.',flush=True)
        result = independent(target,plan,train_margin)
    else:
        print('Checking pair-local labels against shared features',flush=True)
        result = reuse(source,target,plan,verified,int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
    mean,std,n,positive,source_sha = result
    if n!=read(target/'data_summary.json')['train']['states'] or not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError('Invalid target statistics')
    torch_save(path,dict(mean=mean,std=std,states=n,disagreements=positive,
                        scope='all training states, no validation states',contract=plan['contract']))
    atomic_json(receipt,dict(states=n,disagreements=positive,seconds=time.monotonic()-started,
                sha256=sha256(path),reused=source_sha is not None,source_sha256=source_sha,
                source_study=str(source) if source_sha else None,script_sha256=sha256(Path(__file__))))


if __name__=='__main__':
    main()
