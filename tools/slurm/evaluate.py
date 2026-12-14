"""Run the four frozen test datasets with the public evaluator after publication."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cluster import read,write,digest,NAMES

TASKS=('gsm8k','livecodebench','bbh','mmlu_pro')


def run(root,pair):
    runtime=read(root/'runtime.json');work=root/pair;config=read(work/'model_config.json')
    published=read(work/'published.json');checkout=work/'publication_checkout'
    base=work/'evaluation';base.mkdir(exist_ok=True);code=base/'code'
    if not code.exists():
        stage=base/'code.partial';stage.mkdir(exist_ok=True)
        archive=subprocess.Popen(['git','-C',str(checkout),'archive',published['commit'],
                                  'archive/hf_eval','tools/grading/third_party','train/configs','checkpoints/routers.json'],stdout=subprocess.PIPE)
        subprocess.run(['tar','-x','-C',str(stage)],stdin=archive.stdout,check=True)
        if archive.wait():raise RuntimeError('Cannot freeze published evaluator')
        write(stage/'SOURCE.json',dict(commit=published['commit']))
        stage.rename(code)
    if read(code/'SOURCE.json')['commit']!=published['commit']:raise ValueError('Evaluation source changed')
    checkpoint=checkout/published['checkpoint']
    if digest(checkpoint)!=published['sha256']:raise ValueError('Published checkpoint changed')
    # The container provides dependencies; copies make the interpreter executable
    # inside bubblewrap's isolated /env mount. Never execute generated code directly.
    grading=root/('grading_env_'+os.uname().machine)
    with (root/'grading_env.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (grading/'bin/python').exists():
            subprocess.run([sys.executable,'-m','venv','--copies','--without-pip','--system-site-packages',str(grading)],check=True)
    if not shutil.which('bwrap'):raise RuntimeError('bubblewrap required for LiveCodeBench')
    sandbox=['bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv']
    for path in ('/usr','/lib','/lib64'):
        if Path(path).exists():sandbox+=['--ro-bind',path,path]
    sandbox+=['--symlink','usr/bin','/bin','--proc','/proc','--dev','/dev','--tmpfs','/tmp',
              '--ro-bind',str(grading),'/env','--chdir','/tmp','/env/bin/python','-I','-B','-c',
              'import numpy,psutil,tqdm,os,socket; assert not any(os.path.exists(p) for p in ("/cluster","/home","/root")); s=socket.socket(); s.settimeout(0.1); assert s.connect_ex(("1.1.1.1",443)) != 0; print("grading sandbox passed")']
    subprocess.run(sandbox,check=True)
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0,1').split(',')
    if len(devices)<2:raise RuntimeError('Evaluation requires two assigned GPUs')
    def lane(index):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[index],CANARY_WORK=str(base/'cache'))
        for task in TASKS[index::2]:
            study=base/task;entry=code/'archive/hf_eval/evaluate.py'
            common=['--task',task,'--study',str(study),'--router','native_margin_three_'+NAMES[pair],
                    '--small',config['slm'],'--large',config['llm'],'--checkpoint',str(checkpoint),
                    '--benchmark-root',runtime['benchmark_root'],'--grading-env',str(grading)]
            def call(stage,*extra):
                with (base/(task+'-'+stage+'.log')).open('a') as log:
                    subprocess.run([sys.executable,'-P','-u',str(entry),stage,*common,*extra],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            if not (study/'plan.json').exists():call('prepare','--threshold','0.2')
            if not (study/'smoke.json').exists():call('smoke')
            # User-fixed threshold, identical across teachers and tasks; no calibration.
            calibration=read(study/f'calibration/{task}/r2r/result.json')
            if calibration['threshold']!=0.2:raise ValueError('Expected fixed test threshold 0.2')
            for stage in ('generate','grade','report'):call(stage)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lane,range(2)))
    reports={task:read(base/task/'report.json') for task in TASKS}
    if any(value['status']!='complete' for value in reports.values()):raise ValueError('Incomplete test evaluation')
    write(base/'COMPLETE.json',dict(status='complete',publication=published,benchmark_release_sha256=config['benchmark_release_sha256'],reports=reports))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--pair',choices=list(NAMES),required=True)
    a=p.parse_args();run(a.root,a.pair)
