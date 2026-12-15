"""Measure two concurrent GPUs on identical teacher rows in AB then BA order."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.canary.release_io import atomic_json


def summarize(results):
    if len(results) != 2 or {r['rank'] for r in results} != {0,1}:
        raise ValueError('Need two different GPU workers')
    if set(results[0]['ids']) & set(results[1]['ids']):
        raise ValueError('GPU samples overlap')
    elapsed = [max(r['end'][i] for r in results)-min(r['start'][i] for r in results)
               for i in range(4)]
    if min(elapsed) <= 0:
        raise ValueError('Invalid timing')
    states = sum(r['states'] for r in results)
    old = [elapsed[0],elapsed[3]]
    new = [elapsed[1],elapsed[2]]
    ratios = [a/b for a,b in zip(old,new)]
    speedup = sum(old)/sum(new)
    exact = all(r['exact'] for r in results)
    passed = exact and speedup >= 1.05 and min(ratios) >= 1.02
    return dict(status='passed' if passed else 'kept_original',gpus=2,states=states,
                speedup=speedup,rounds=ratios,exact=exact,original_seconds=old,fast_seconds=new,
                original_states_per_second=2*states/sum(old),fast_states_per_second=2*states/sum(new),
                results=results)


def worker(rank, a, sync):
    import torch
    torch.cuda.set_device(rank)
    from tools.slurm.teacher_speed import legacy, extract_teacher
    train, pair, plan = legacy(a.study,a.frozen_code)
    pin = plan['model_pins']['llm']
    for name, expected in pin['files'].items():
        if train.sha256(Path(pin['path'])/name) != expected:
            raise ValueError('Changed teacher weights')
    model = pair.load_model(pin['path'],pin['revision'],'cuda:'+str(rank))
    original = pair.extract_states
    # Each worker uses a different shard. Include the longest actual sequence
    # and a fixed contiguous sample for ordinary short and medium-length rows.
    shard = (0,259)[rank]
    rows = list(train.read_jsonl(a.study/f'input/extract-train-{shard:03d}.jsonl'))
    selected = rows[:20]
    for n in (512,4096,8192,16384,32768):
        row = min(rows,key=lambda r:abs(len(r['input_ids'])-n))
        if row not in selected:
            selected.append(row)
    del rows
    ids = [r['record']['id'] for r in selected]
    work = a.receipt.parent/f'gpu-{rank}'
    work.mkdir()
    inputs = work/'input'
    inputs.mkdir()
    def extract(name, fn, sample):
        # Only the sample files and outputs live under the benchmark. The
        # original train.extract performs real cache checks and label writes.
        dest = work/name
        dest.mkdir()
        (dest/'input').symlink_to(inputs)
        pair.extract_states = fn
        session = dict(study=str(dest),plan=plan,models=dict(llm=model))
        args = SimpleNamespace(study=dest,split='train',shard=sample,mode='teacher',
                               slm_device='cpu',llm_device='cuda:'+str(rank))
        train.extract(args,session)
        torch.cuda.synchronize()
        return dest/'artifacts/labels/train'
    for index, records in enumerate((selected,selected[:1])):
        (inputs/f'extract-train-{index:03d}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    extract('warm-old',original,1)
    extract('warm-fast',extract_teacher,1)
    starts, ends, outputs = [], [], []
    for i,fn in enumerate((original,extract_teacher,extract_teacher,original)):
        sync.wait(timeout=1200)
        starts.append(time.monotonic())
        outputs.append(extract(str(i),fn,0))
        ends.append(time.monotonic())
        print(json.dumps(dict(rank=rank,phase=i,seconds=ends[-1]-starts[-1])),flush=True)
    sync.wait(timeout=1200)
    exact = True
    for key in ids:
        items = [torch.load(out/(key+'.pt'),map_location='cpu',weights_only=True) for out in outputs]
        for i,j in ((0,1),(3,2)):
            for field in ('margin','large_candidates','small_candidates','disagree'):
                exact &= torch.equal(items[i][field],items[j][field])
            exact &= items[i]['slm_features']==items[j]['slm_features']
    atomic_json(work/'result.json',dict(rank=rank,ids=ids,states=sum(len(r['positions']) for r in selected),
                                        longest=max(len(r['input_ids']) for r in selected),
                                        exact=exact,start=starts,end=ends))


def main():
    import torch
    import torch.multiprocessing as mp
    from tools.slurm.teacher_speed import digest
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--frozen-code',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True)
    a = p.parse_args()
    if torch.cuda.device_count()!=2:
        raise ValueError('Expected exactly two visible GPUs')
    a.receipt.parent.mkdir(parents=True,exist_ok=True)
    mp.spawn(worker,args=(a,mp.get_context('spawn').Barrier(2)),nprocs=2,join=True)
    result = summarize([json.loads((a.receipt.parent/f'gpu-{i}/result.json').read_text()) for i in range(2)])
    result.update(plan_sha256=digest(a.study/'plan.json'),
                  implementation_sha256=digest(Path(__file__).resolve().parents[1]/'canary/teacher_fast.py'))
    atomic_json(a.receipt,result)
    print(json.dumps({k:v for k,v in result.items() if k!='results'}),flush=True)


if __name__=='__main__':
    main()
