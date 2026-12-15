"""Conditionally replace only a measured, bitwise-equivalent teacher stage."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess


def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def command(args):return subprocess.check_output(args,text=True).strip()
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True)
    a=p.parse_args();plan=read(a.plan);root=a.plan.parent;pair=plan['pair']
    result=root/(pair+'_ACTIVATION.json')
    with (root/(pair+'_activation.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if result.exists():return
        receipt=Path(plan['receipt'])
        if not receipt.exists() or read(receipt).get('status')!='passed':
            write(result,dict(status='kept_original',reason='GPU parity/performance gate did not pass'));return
        gate=read(receipt)
        # Demand a clear aggregate gain and a gain in both alternating rounds.
        rounds=[sum(r['seconds']['original'][i] for r in gate['results'])/sum(r['seconds']['fast'][i] for r in gate['results']) for i in range(2)]
        if gate['speedup']<1.05 or min(rounds)<1.02 or not all(r['exact'] for r in gate['results']):
            write(result,dict(status='kept_original',reason='Measured gain too small or inconsistent',speedup=gate['speedup'],rounds=rounds));return
        code=Path(plan['code']);study=Path(plan['study']);base=Path(plan['base'])
        source=read(root/'SOURCE_LOCK.json')
        for relative,expected in source['files'].items():
            if digest(code/relative)!=expected:raise ValueError('Published accelerator source changed')
        if gate['plan_sha256']!=digest(study/'plan.json') or gate['implementation_sha256']!=digest(code/'tools/canary/teacher_fast.py'):
            raise ValueError('GPU gate identity changed')
        scheduled_path=base/pair/'scheduled.json';scheduled=read(scheduled_path)
        if scheduled['teacher']!=plan['old_teacher'] or scheduled['fit_and_publish']!=plan['fit']:
            raise ValueError('Active schedule changed; leave it untouched')
        old=command(['scontrol','show','job',plan['old_teacher'],'-o'])
        fit=command(['scontrol','show','job',plan['fit'],'-o'])
        if 'JobState=RUNNING ' not in old or 'JobState=PENDING ' not in fit:
            write(result,dict(status='kept_original',reason='Original task no longer running or downstream no longer pending'));return
        if 'afterok:'+plan['old_teacher'] not in fit:raise ValueError('Downstream dependency changed')
        # The new task cannot start while the old allocation is alive. Rebind
        # downstream first, then cancel; a partial controller failure is safe.
        cmd=['sbatch','--parsable','--account=nn9851k','--partition=accel','--nodes=1','--gpus-per-node=2','--cpus-per-task=8','--mem=192G','--time=7-00:00:00','--job-name=nm3-fast-'+pair,'--dependency=afterany:'+plan['old_teacher'],'--output='+str(root/(pair+'-fast-%j.out')),'--error='+str(root/(pair+'-fast-%j.err')),str(code/'tools/slurm/teacher_speed.slurm'),str(code),str(study),str(plan['frozen_code']),str(receipt),'run']
        journal=root/(pair+'_CONTINUATION.json')
        if journal.exists():raise ValueError('Continuation already submitted; inspect journal before recovery')
        job=command(cmd).split(';')[0]
        write(journal,dict(job=job,command=cmd,old_teacher=plan['old_teacher'],fit=plan['fit'],status='submitted'))
        try:
            command(['scontrol','update','JobId='+plan['fit'],'Dependency=afterok:'+job])
            actual=command(['scontrol','show','job',plan['fit'],'-o'])
            if 'afterok:'+job not in actual:raise ValueError('Updated fit dependency not verified')
        except Exception:
            # Restore the live original dependency before removing the queued
            # replacement. If restoration fails, retain both jobs for recovery.
            command(['scontrol','update','JobId='+plan['fit'],'Dependency=afterok:'+plan['old_teacher']])
            restored=command(['scontrol','show','job',plan['fit'],'-o'])
            if 'afterok:'+plan['old_teacher'] not in restored:raise ValueError('Dependency rollback failed; inspect continuation journal')
            command(['scancel',job]);raise
        write(journal,dict(job=job,command=cmd,old_teacher=plan['old_teacher'],fit=plan['fit'],status='dependency_verified'))
        command(['scancel',plan['old_teacher']])
        scheduled['teacher']=job;scheduled['previous_teacher']=plan['old_teacher']
        scheduled['teacher_acceleration']=dict(commit=source['commit'],receipt=str(receipt),speedup=gate['speedup'])
        write(scheduled_path,scheduled)
        actual=command(['scontrol','show','job',job,'-o'])
        write(result,dict(status='switched',job=job,old_teacher=plan['old_teacher'],fit=plan['fit'],speedup=gate['speedup'],rounds=rounds,scheduler=actual))


if __name__=='__main__':main()
