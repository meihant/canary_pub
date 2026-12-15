"""Verify sharing against actual matching teacher labels in an isolated study."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.slurm import shared_normalization as norm


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--shard',type=int,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(Path(norm.read(args.root/'runtime.json')['code'])/'train'))
    import train
    from scripts import train_margin
    a,b=[args.root/f'qwen3_06b_{size}/study' for size in ('8b','32b')]
    source_plan,target_plan=[norm.read(d/'plan.json') for d in (a,b)]
    assert norm.compatible(source_plan,target_plan)
    assert not norm.compatible(source_plan,dict(target_plan,top_k=1))
    with tempfile.TemporaryDirectory() as temp:
        source,target=[Path(temp)/s for s in ('source','target')]
        records=[]
        for full in norm.read_jsonl(a/f'input/extract-train-{args.shard:03d}.jsonl'):
            records.append(full['record'])
            if len(records)==12:
                break
        assert len(records)==12
        for study,real,plan in [(source,a,source_plan),(target,b,target_plan)]:
            (study/'input').mkdir(parents=True)
            (study/'artifacts').mkdir()
            (study/'artifacts/labels').symlink_to(real/'artifacts/labels')
            (study/'input/train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            norm.atomic_json(study/'plan.json',plan)
        assert norm.source_statistics(source,target_plan) is None
        mean,std,n,hard,_=norm.independent(source,source_plan,train_margin)
        path=source/'artifacts/normalization.pt'
        norm.torch_save(path,dict(mean=mean,std=std,states=n,disagreements=hard,
                                scope='all training states, no validation states',contract=source_plan['contract']))
        norm.atomic_json(source/'normalization.json',dict(sha256=norm.sha256(path),states=n))
        baseline=norm.independent(target,target_plan,train_margin)
        verified=norm.source_statistics(source,target_plan)
        shared=norm.reuse(source,target,target_plan,verified,2)
        assert all(torch.equal(shared[i],baseline[i]) for i in (0,1))
        assert shared[2:4]==baseline[2:4] and hard!=baseline[3]
        print(dict(rows=len(records),states=n,source_disagreements=hard,target_disagreements=shared[3],
                   mean_and_std_exact=True,independent_counts_match=True))
        norm.atomic_json(source/'normalization.json',dict(sha256='bad',states=n))
        try:
            norm.source_statistics(source,target_plan)
        except ValueError:
            return
        raise AssertionError('Invalid normalization digest accepted')


if __name__=='__main__':
    main()
