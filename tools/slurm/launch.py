"""Freeze, check, and launch the published shared-Qwen workflow on Olivia."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cluster import read,write,submit,submit_development

PAIRS=('qwen3_06b_8b','qwen3_06b_32b')
REPO=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['init','check-slm','start-slm','check','start']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--benchmark-root',type=Path);p.add_argument('--reuse-downloads',type=Path)
    p.add_argument('--import-responses-from',type=Path)
    p.add_argument('--shared-slm-root',type=Path,help='Reuse an already submitted published SLM producer without recomputing features')
    p.add_argument('--shared-development-root',type=Path,help='Reuse an existing validation producer and its exact cache')
    a=p.parse_args();root=a.root.resolve()
    if a.stage=='init':
        if root.exists():raise FileExistsError('Use a fresh immutable run root')
        if not a.benchmark_root or not a.reuse_downloads:p.error('init requires --benchmark-root and --reuse-downloads')
        commit=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
        root.mkdir(parents=True);(root/'logs').mkdir();code=root/('code_'+commit[:8]);code.mkdir()
        archive=subprocess.Popen(['git','-C',str(REPO),'archive',commit,'train','tools','code_tests/test_train_*.py','code_tests/smoke_preprocessing.py','archive/hf_eval','checkpoints/routers.json','baseline'],stdout=subprocess.PIPE)
        subprocess.run(['tar','-x','-C',str(code)],stdin=archive.stdout,check=True)
        if archive.wait():raise RuntimeError('git archive failed')
        runtime=dict(code=str(code),commit=commit,benchmark_root=str(a.benchmark_root.resolve()),logs=str(root/'logs'),
                     active_pairs=list(PAIRS),shared_qwen_pipeline=True,early_slm=True,test_tasks=['gsm8k','livecodebench','bbh','mmlu_pro'],test_threshold=0.2)
        if a.import_responses_from:runtime['development_imports']=dict(qwen3=str(a.import_responses_from.resolve()))
        write(root/'runtime.json',runtime)
        for pair in PAIRS:
            work=root/pair;work.mkdir()
            receipts=read(a.reuse_downloads/pair/'downloads.json')
            if any(v.get('status')!='complete' for v in receipts.values()):raise ValueError('Downloads incomplete')
            config=read(code/'train/configs'/f'{pair}.json')
            for key in ('slm','llm'):config[key]=receipts[key]['path']
            if a.shared_slm_root:
                shared=a.shared_slm_root.resolve();old=read(shared/'runtime.json')
                if old['benchmark_root']!=runtime['benchmark_root']:raise ValueError('Shared producer benchmark differs')
                if read(shared/PAIRS[0]/'model_config.json')['slm']!=config['slm']:raise ValueError('Shared producer SLM differs')
                config['slm_feature_cache']=str(shared/'slm_feature_cache')
                if pair==PAIRS[0]:
                    for name in ('corpus','slm_study'):(work/name).symlink_to(shared/PAIRS[0]/name)
            write(work/'downloads.json',receipts);write(work/'model_config.json',config)
        if a.shared_slm_root:
            producer=read(a.shared_slm_root/'shared_slm_submitted.json')
            producer['producer_root']=str(a.shared_slm_root.resolve())
            write(root/'shared_slm_submitted.json',producer)
        if a.shared_development_root:
            prior=a.shared_development_root.resolve();old=read(prior/'runtime.json')
            if old['benchmark_root']!=runtime['benchmark_root']:raise ValueError('Validation release differs')
            before=read(prior/PAIRS[0]/'model_config.json');after=read(root/PAIRS[0]/'model_config.json')
            for key in ('slm','family','context_window','benchmark_release_sha256'):
                if before.get(key)!=after.get(key):raise ValueError('Validation configuration differs: '+key)
            (root/'validation_cache').symlink_to(prior/'validation_cache',target_is_directory=True)
            producer=read(prior/'qwen3_development_submitted.json')
            producer['producer_root']=str(prior)
            write(root/'qwen3_development_submitted.json',producer)
        print(json.dumps(runtime));return
    runtime=read(root/'runtime.json')
    # Submit using the exact frozen cluster.py rather than the editable checkout.
    import importlib.util
    frozen = Path(runtime['code'])
    script = frozen / 'tools/slurm/cluster.py'
    if not script.is_file():
        script = frozen / 'train/cluster.py'
    spec=importlib.util.spec_from_file_location('frozen_cluster',script)
    frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
    remote=subprocess.check_output(['git','-C',str(REPO),'ls-remote','origin','refs/heads/main'],text=True).split()[0]
    if remote!=runtime['commit']:raise ValueError('Publish the frozen commit before launching any jobs')
    if a.stage=='check-slm':
        receipt=root/'slm_check_submitted.json'
        if receipt.exists():raise FileExistsError('SLM check already submitted')
        job=frozen.submit(root,PAIRS[0],'check-slm');write(receipt,dict(job=job,commit=remote));print(job);return
    if a.stage=='start-slm':
        receipt=root/'shared_slm_submitted.json'
        if receipt.exists():raise FileExistsError('Shared SLM already submitted')
        check=read(root/'slm_check_submitted.json')
        if check['commit']!=remote:raise ValueError('SLM check uses another commit')
        corpus=frozen.submit(root,PAIRS[0],'corpus')
        slm=frozen.submit(root,PAIRS[0],'slm',corpus+':'+check['job'])
        write(receipt,dict(job=slm,corpus=corpus,slm_check=check['job'],commit=remote,gpus=4))
        print(json.dumps(dict(corpus=corpus,slm=slm)));return
    if a.stage=='check':
        receipt=root/'checks_submitted.json'
        if receipt.exists():raise FileExistsError('Checks already submitted; inspect receipt')
        jobs={pair:frozen.submit(root,pair,'check') for pair in PAIRS}
        write(receipt,dict(commit=runtime['commit'],jobs=jobs));print(json.dumps(jobs));return
    if (root/'started.json').exists():raise FileExistsError('Production already submitted; inspect receipt')
    remote=subprocess.check_output(['git','-C',str(REPO),'ls-remote','origin','refs/heads/main'],text=True).split()[0]
    if remote!=runtime['commit']:raise ValueError('Publish the checked commit before starting production')
    for pair in PAIRS:
        smoke=read(root/pair/'gpu_smoke/passed.json');evaluation=read(root/pair/'eval_preflight/PASSED.json')
        if smoke['code_commit']!=remote or evaluation['commit']!=remote:raise ValueError('Stale gates')
        if smoke['status']!='passed' or evaluation['status']!='passed':raise ValueError('Failed gates')
    slm=read(root/'shared_slm_submitted.json')['job']
    development=frozen.submit_development(root,PAIRS[0])
    jobs={pair:frozen.submit(root,pair,'prepare',development+':'+slm) for pair in PAIRS}
    write(root/'started.json',dict(commit=remote,development=development,prepare=jobs))
    print(json.dumps(dict(development=development,prepare=jobs)))


if __name__=='__main__':main()
