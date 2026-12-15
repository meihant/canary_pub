"""Scale a running frozen teacher pool when its larger allocation is available."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.canary.release_io import atomic_json


def read(path):
    return json.loads(path.read_text())


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def job(job_id):
    fields = command('scontrol', 'show', 'job', job_id, '-o').split()
    return dict(field.split('=', 1) for field in fields if '=' in field)


def handoff(work, old, fit, new, workers):
    schedule = work/'scheduled.json'
    state = read(schedule)
    if state['fit_and_publish'] != fit or state['teacher'] not in (old, new):
        raise ValueError('Schedule changed')
    downstream = job(fit)
    if downstream['JobState'] != 'PENDING':
        raise ValueError('Fit already released')
    current = downstream['Dependency'].removesuffix('(unfulfilled)')
    if current not in ('afterok:'+old, 'afterok:'+new):
        raise ValueError('Unexpected fit dependency')
    if current == 'afterok:'+old:
        previous = job(old)
        if previous['JobState'] != 'RUNNING' or previous['JobName'] != 'nm3-'+work.name+'-teacher':
            raise ValueError('Original teacher no longer active')
        command('scontrol','update','JobId='+fit,'Dependency=afterok:'+new)
        try:
            if job(fit)['Dependency'].removesuffix('(unfulfilled)') != 'afterok:'+new:
                raise ValueError('Could not verify fit dependency')
        except Exception:
            command('scontrol','update','JobId='+fit,'Dependency=afterok:'+old)
            raise
    # An allocation restart can arrive after the dependency was already moved.
    def old_state():
        rows = command('squeue','-h','-u',os.environ['USER'],'-o','%i %T')
        return dict(row.split() for row in rows.splitlines()).get(old)
    try:
        if old_state() == 'RUNNING':
            command('scancel',old)
    except Exception:
        if job(old)['JobState']=='RUNNING':
            command('scontrol','update','JobId='+fit,'Dependency=afterok:'+old)
        raise
    for _ in range(120):
        if old_state() is None:
            break
        time.sleep(2)
    else:
        raise RuntimeError('Old workers still own queue locks')
    state.update(previous_teacher=old,teacher=new,teacher_workers=workers)
    atomic_json(schedule,state)
    print(json.dumps(state),flush=True)


def check(a):
    from tools.slurm.paired_teacher import summarize
    receipt = read(a.receipt)
    expected = summarize(receipt['results'])
    if receipt.get('status') != 'passed' or expected['status'] != 'passed':
        return False
    for key,path in [('plan_sha256',a.study/'plan.json'),
                     ('implementation_sha256',Path(__file__).resolve().parents[1]/'canary/teacher_fast.py')]:
        if receipt[key] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('Benchmark binding changed')
    return True


def submit(a):
    path = a.receipt.parent/'continuation.json'
    if path.exists():
        raise ValueError('A continuation already exists')
    if not check(a):
        atomic_json(path,dict(status='kept_original',teacher=a.old))
        return
    if job(a.old)['JobState'] != 'RUNNING' or job(a.fit)['Dependency'] != 'afterok:'+a.old+'(unfulfilled)':
        raise ValueError('Original schedule changed')
    code = Path(__file__).resolve().parents[2]
    cmd = ['sbatch','--parsable','--account=nn9851k','--partition=accel',
           '--job-name=nm3-fast4-'+a.study.parent.name,
           '--output='+str(path.parent/'four-%j.out'),'--error='+str(path.parent/'four-%j.err'),
           str(code/'tools/slurm/scale_teacher.slurm'),str(code),str(a.study),
           str(a.frozen_code),str(a.receipt),a.old,a.fit]
    new = command(*cmd).split(';')[0]
    atomic_json(path,dict(status='queued',teacher=new,previous_teacher=a.old,command=cmd))
    print('Queued four-GPU teacher',new,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['submit','check','handoff'])
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--frozen-code',type=Path,required=True)
    p.add_argument('--old',required=True)
    p.add_argument('--fit',required=True)
    a = p.parse_args()
    if a.phase == 'submit':
        submit(a)
        return
    if not check(a):
        raise ValueError('Two-GPU comparison did not pass')
    if a.phase == 'check':
        import torch
        from tools.slurm.teacher_speed import legacy
        _,_,plan = legacy(a.study,a.frozen_code)
        if torch.cuda.device_count()!=4:
            raise ValueError('Expected four visible devices')
        for i in range(4):
            torch.ones(1,device=f'cuda:{i}').cpu()
        tasks = read(a.study/'queue_teacher/tasks.json')
        expected = {('train',i) for i in range(plan['extraction_shards'])} | {('validation',0)}
        if len(tasks)!=len(expected) or {(t['split'],t['shard']) for t in tasks} != expected:
            raise ValueError('Incomplete queue')
        plan_sha = read(a.receipt)['plan_sha256']
        for t in tasks:
            source = f"input/extract-{t['split']}-{t['shard']:03d}.jsonl"
            if (t['mode']!='teacher' or t['plan_sha256']!=plan_sha
                    or t['source_sha256']!=plan['artifact_sha256'][source]):
                raise ValueError('Queue changed')
    else:
        handoff(a.study.parent,a.old,a.fit,os.environ['SLURM_JOB_ID'],4)
        atomic_json(a.receipt.parent/'handoff.json',read(a.study.parent/'scheduled.json'))


if __name__ == '__main__':
    main()
