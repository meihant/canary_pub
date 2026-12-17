"""Resume original GitHub teacher pools, with separate Slurm resources per stage."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cluster import NAMES, digest, read, write, validate_checkpoint

# GPUs, CPU cores, RAM in GiB, time limit in hours. Each trial reads all
# training features five times. The scheduler releases each GPU on completion.
RESOURCES = {
    'teacher': (4,16,384,None), 'normalize': (1,8,96,36),
    'trial': (1,8,96,168),
    'publish': (0,2,16,2),
}


TEACHER_HOURS = {'qwen3_06b_8b':30, 'qwen3_06b_32b':60}


def verify_queue(study,plan):
    tasks = read(study/'queue_teacher/tasks.json')
    expected = {('train',i) for i in range(plan['extraction_shards'])} | {('validation',0)}
    if len(tasks)!=len(expected) or {(t['split'],t['shard']) for t in tasks} != expected:
        raise ValueError('Incomplete teacher queue')
    sha = digest(study/'plan.json')
    for t in tasks:
        source = f"input/extract-{t['split']}-{t['shard']:03d}.jsonl"
        if (t['mode']!='teacher' or t['plan_sha256']!=sha
                or t['source_sha256']!=plan['artifact_sha256'][source]):
            raise ValueError('Teacher inputs changed')


def schedule(root,pair,run):
    """Submit a held chain for inspection before releasing the first stage."""
    work = root/pair
    study = work/'study'
    plan = read(study/'plan.json')
    verify_queue(study,plan)
    runtime = read(root/'runtime.json')
    original = read(work/'scheduled.json')
    if pair not in runtime['active_pairs'] or pair not in ('qwen3_06b_8b','qwen3_06b_32b'):
        raise ValueError('Expected active Qwen pair')
    if read(work/'gpu_smoke/passed.json')['code_commit']!=runtime['commit']:
        raise ValueError('Unmatched smoke')
    if read(work/'capacity_passed.json')['commit']!=runtime['commit']:
        raise ValueError('Unmatched capacity check')
    if (run/pair/'chain.json').exists():
        raise FileExistsError('Inspect submitted jobs before retrying')
    (run/pair).mkdir(parents=True,exist_ok=True)
    data = dict(original=original,launcher_commit=read(run/'SOURCE_LOCK.json')['commit'],
                training_commit=runtime['commit'],plan_sha256=digest(study/'plan.json'),
                checkpoint='checkpoints/native_margin_three_'+NAMES[pair]+'.pt',jobs={})
    for phase,(gpus,cores,mem,hours) in RESOURCES.items():
        if phase=='normalize' and pair=='qwen3_06b_32b':
            gpus = 0
        hours = hours or TEACHER_HOURS[pair]
        cmd = ['sbatch','--parsable','--account=nn9851k','--nodes=1',
               '--partition='+('accel' if gpus else 'small'),
               '--job-name=nm3-'+pair+'-'+phase+'-original',
               '--cpus-per-task='+str(cores),'--mem='+str(mem)+'G',
               '--time='+str(hours)+':00:00',
               '--output='+str(run/pair/'%x-%A_%a.out'),'--error='+str(run/pair/'%x-%A_%a.err')]
        if gpus:
            cmd.append('--gpus-per-node='+str(gpus))
        if phase=='teacher':
            cmd.extend(['--hold','--requeue','--signal=B:USR1@300'])
        else:
            cmd.extend(['--dependency=afterok:'+previous,'--kill-on-invalid-dep=yes'])
        if phase=='trial':
            trials = len(plan['learning_rates'])
            cmd.append(f'--array=0-{trials-1}%{min(trials,4)}')
        cmd += [str(HERE/'original_pool.slurm'),str(root),pair,str(run),phase]
        previous = subprocess.check_output(cmd,text=True).strip().split(';')[0]
        data['jobs'][phase] = dict(job=previous,command=cmd,gpus=gpus,hours=hours)
        write(run/pair/'chain.json',data)
        print(pair, phase, previous, gpus, hours, flush=True)


def handoff(work,run,chain):
    """Only retire the original workers after the new allocation passes checks."""
    import time
    receipt = run/work.name/'handoff.json'
    job = os.environ['SLURM_JOB_ID']
    if job != chain['jobs']['teacher']['job']:
        raise ValueError('Unexpected allocation')
    if receipt.exists() and read(receipt)['teacher']==job:
        return
    old = chain['original']['teacher']
    scheduled = read(work/'scheduled.json')
    if scheduled['teacher'] not in (old,job):
        raise ValueError('Different teacher now owns this study')
    def active():
        rows = subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i %j %T'],text=True)
        return {row.split()[0]:row.split()[1:] for row in rows.splitlines()}
    jobs = active()
    if old in jobs:
        if jobs[old][0]!='nm3-'+work.name+'-teacher':
            raise ValueError('Unexpected old job name')
        if jobs[old][1]=='RUNNING':
            subprocess.run(['scancel',old],check=True)
        for _ in range(120):
            if old not in active():
                break
            time.sleep(2)
        else:
            raise RuntimeError('Old workers still active')
    updated = dict(shared_slm=scheduled['shared_slm'],previous_teacher=old,teacher_workers=4,
                   commit=chain['training_commit'],launcher_commit=chain['launcher_commit'],
                   checkpoint=chain['checkpoint'],**{k:v['job'] for k,v in chain['jobs'].items()})
    write(work/'scheduled.json',updated)
    write(receipt,updated)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['schedule','check','handoff','select-best'])
    p.add_argument('root',type=Path)
    p.add_argument('pair',choices=list(NAMES))
    p.add_argument('run',type=Path)
    a = p.parse_args()
    work = a.root/a.pair
    study = work/'study'
    if a.phase=='schedule':
        schedule(a.root,a.pair,a.run)
        return
    runtime = read(a.root/'runtime.json')
    chain = read(a.run/a.pair/'chain.json')
    if chain['training_commit']!=runtime['commit'] or digest(study/'plan.json')!=chain['plan_sha256']:
        raise ValueError('Frozen training identity changed')
    if a.phase=='handoff':
        handoff(work,a.run,chain)
    elif a.phase=='check':
        import torch
        if torch.cuda.device_count()!=4:
            raise ValueError('Expected four GPUs')
        for device in range(4):
            torch.ones(1,device=f'cuda:{device}').cpu()
        sys.path.insert(0,str(Path(runtime['code'])/'train'))
        import train
        plan = train.verify(study)
        verify_queue(study,plan)
        for name,sha in plan['model_pins']['llm']['files'].items():
            if digest(Path(plan['model_pins']['llm']['path'])/name)!=sha:
                raise ValueError('Teacher weights changed')
        print('Verified original code, study, model, queue and four GPUs',flush=True)
    else:
        sys.path.insert(0,str(Path(runtime['code'])/'train'))
        import train
        plan = train.verify(study)
        if hasattr(train,'select'):
            select = train.select
        else:
            from scripts.train_margin import select
        select_best(work,plan,chain,select)


def checked_grid(study,plan):
    """Require every scheduled checkpoint from every completed trial."""
    if plan.get('matched_final_epoch') is not None:
        raise ValueError('Fixed-epoch studies cannot publish the search winner')
    rows = []
    for lr in plan['learning_rates']:
        trial = read(study/f'training/lr-{lr:.0e}.json')
        schedule = read(study/f'training/schedule-lr-{lr:.0e}.json')['checkpoints']
        if (trial['status']!='complete' or [s['epoch'] for s in schedule]!=plan['training_epochs']
                or len(trial['candidates'])!=len(schedule)):
            raise ValueError('Incomplete validation grid')
        for candidate,slot in zip(trial['candidates'],schedule):
            step = slot['step']
            expected = study/f'artifacts/checkpoints/lr-{lr:.0e}/step-{step:05d}.pt'
            bce = candidate['validation']['soft_bce']
            if (candidate['learning_rate']!=lr or candidate['step']!=step
                    or candidate['epoch']!=slot['epoch'] or candidate['contract']!=plan['contract']
                    or candidate['validation_states']<=0 or not math.isfinite(bce) or bce<0
                    or candidate['selection_score']!=-bce or Path(candidate['checkpoint'])!=expected
                    or digest(expected)!=candidate['checkpoint_sha256']):
                raise ValueError(f'Invalid validation candidate at {expected}')
            rows.append(candidate)
    if not rows or len({(r['learning_rate'],r['epoch']) for r in rows})!=len(rows):
        raise ValueError('Empty or duplicate validation grid')
    return rows


def select_best(work,plan,chain,select):
    """Run only the pinned selector and verify the exact checkpoint it copied."""
    study = work/'study'
    rows = checked_grid(study,plan)
    best = min(rows,key=lambda r:(r['validation']['soft_bce'],r['step'],r['learning_rate']))
    select(study,plan)
    done = read(study/'training_complete.json')
    checkpoint = study/'artifacts/d_head.pt'
    if (done['status']!='complete' or done['selected']!=best or done['candidates']!=rows
            or Path(done['deployment_checkpoint'])!=checkpoint
            or done['deployment_checkpoint_sha256']!=best['checkpoint_sha256']
            or digest(checkpoint)!=best['checkpoint_sha256']):
        raise ValueError('Deployment head differs from the validation winner')
    count = validate_checkpoint(checkpoint,expected=best)
    search = study/'hyperparameter_search.json'
    write(search,dict(status='complete',learning_rates=plan['learning_rates'],
          epochs=plan['training_epochs'],seed=plan['seed'],metric='minimum validation state-mean soft BCE',
          selected=best,candidates=rows,test_used=False,validation_merged_into_train=False,
          plan_sha256=chain['plan_sha256']))
    write(work/'publication_ready.json',dict(mode='search_best',sha256=best['checkpoint_sha256'],
          finite_tensors=count,commit=chain['training_commit'],launcher_commit=chain['launcher_commit'],
          search_sha256=digest(search)))
    print('Selected',best['learning_rate'],best['epoch'],best['validation']['soft_bce'],best['checkpoint_sha256'])


if __name__=='__main__':
    main()
