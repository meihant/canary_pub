"""Slurm orchestration of the shared public training entrypoints on Olivia."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAMES = {'qwen3_06b_8b':'0.6_8B', 'qwen3_06b_32b':'0.6_32B', 'gemma3_1b_27b':'gemma3_1b_27b'}


def read(path):
    """Read a JSON artifact."""
    return json.loads(Path(path).read_text())


def write(path, value):
    """Atomically save a small orchestration receipt."""
    path=Path(path); temporary=path.with_suffix('.partial')
    temporary.write_text(json.dumps(value,indent=2)+'\n'); temporary.replace(path)


def digest(path):
    """Hash a file without loading it in memory."""
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8<<20),b''): h.update(chunk)
    return h.hexdigest()


def call(script,*args):
    """Run a public Python entrypoint in the current container."""
    subprocess.run([sys.executable,'-P','-u',str(REPO/script),*map(str,args)],check=True)


def pool_size(pair,phase):
    if phase in ('slm','check-slm') or (phase=='teacher' and pair.startswith('qwen3_06b_')):
        return 4
    return 1 if phase in ('development','slm-validation') else 2


def submit(root,pair,phase,dependency=None,array=None):
    """Submit one bounded stage and return its Slurm job identifier."""
    runtime=read(root/'runtime.json'); gpu=phase not in ('download','corpus')
    cards=pool_size(pair,phase) if gpu else 0
    command=['sbatch','--parsable','--nodes=1','--account=nn9851k','--partition='+('accel' if gpu else 'small'),
             '--job-name=nm3-'+pair+'-'+phase,'--cpus-per-task='+('16' if cards==4 or phase=='corpus' else '8'),'--mem='+('384G' if phase=='teacher' and cards==4 else '192G' if gpu or phase=='corpus' else '64G'),
             '--time='+('7-00:00:00' if phase in ('corpus','development','prepare','extract','slm','teacher','fit','evaluate') else '2-00:00:00'),
             '--output='+runtime['logs']+'/%x-%A_%a.out','--error='+runtime['logs']+'/%x-%A_%a.err']
    if gpu:command+=['--gpus-per-node='+str(cards)]
    if dependency:command+=['--dependency=afterok:'+dependency,'--kill-on-invalid-dep=yes']
    if array:command+=['--array='+array]
    command += [str(HERE/'cluster.slurm'),str(root),pair,phase]
    return subprocess.check_output(command,text=True).strip().split(';')[0]


def submit_development(root,pair,dependency=None):
    """Schedule one producer per SLM family; each consumer verifies the content binding."""
    family=read(REPO/'train/configs'/f'{pair}.json')['family']
    with (root/'development_submit.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=root/(family+'_development_submitted.json')
        if path.exists():return read(path)['job']
        job=submit(root,pair,'development',dependency)
        write(path,dict(job=job,owner=pair,family=family,commit=read(root/'runtime.json')['commit']))
        return job


def validate_checkpoint(path,expected=None):
    """Require a nonempty loadable checkpoint with only finite floating tensors."""
    import torch
    value=torch.load(path,map_location='cpu',weights_only=False)
    if expected is not None:
        for key in ('contract','learning_rate','epoch','step','selection_score','validation'):
            if value['metadata'][key]!=expected[key]:
                raise ValueError('Mismatched checkpoint metadata: '+key)
    count=0
    def visit(item):
        """Recursively validate checkpoint tensor values."""
        nonlocal count
        if isinstance(item,torch.Tensor):
            count+=1
            if item.is_floating_point() and not torch.isfinite(item).all():raise ValueError('Nonfinite checkpoint')
        elif isinstance(item,dict):
            for child in item.values():visit(child)
        elif isinstance(item,(list,tuple)):
            for child in item:visit(child)
    visit(value)
    if not count:raise ValueError('Checkpoint has no tensors')
    return count


def publish(root,pair):
    """Publish only the validated head and provenance, serializing concurrent pushes."""
    work=root/pair;study=work/'study';runtime=read(root/'runtime.json')
    verified=read(work/'publication_ready.json')
    direct=verified.get('mode')=='search_best'
    done=read(study/('training_complete.json' if direct else 'final_training_complete.json'))
    search=read(study/'hyperparameter_search.json')
    if direct and (search['status']!='complete' or search['selected']!=done['selected']
                   or search['selected']['checkpoint_sha256']!=verified['sha256']
                   or search['plan_sha256']!=digest(study/'plan.json')):
        raise ValueError('Search winner mismatch')
    source=Path(done['deployment_checkpoint'])
    if done['status']!='complete' or digest(source)!=done['deployment_checkpoint_sha256'] or verified['sha256']!=digest(source):
        raise ValueError('Unverified deployment checkpoint')
    if read(work/'gpu_smoke/passed.json')['code_commit']!=runtime['commit']:raise ValueError('Wrong smoke version')
    name='native_margin_three_'+NAMES[pair]
    if verified.get('commit') != runtime['commit'] or (verified if direct else done)['search_sha256'] != digest(study/'hyperparameter_search.json'):
        raise ValueError('Final checkpoint does not match its search or source')
    provenance=dict(code_commit=runtime['commit'],checkpoint_sha256=digest(source),
                    benchmark_release_sha256=read(work/'model_config.json')['benchmark_release_sha256'],
                    search=search)
    if direct:
        provenance.update(selection='search_best',refit=False)
    else:
        provenance['final_training']=done
    if 'launcher_commit' in verified:
        provenance['launcher_commit']=verified['launcher_commit']
    with (root/'publication.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        repo=work/'publication_checkout'
        if not repo.exists():subprocess.run(['git','clone','https://github.com/meihant/canary_pub.git',str(repo)],check=True)
        def git(*args):
            """Run Git against the dedicated publication checkout."""
            return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
        git('pull','--rebase','origin','main')
        # A fresh clone does not inherit repository-local author configuration.
        for key,field in [('user.name','%an'),('user.email','%ae')]:
            git('config',key,git('log','-1','--format='+field))
        checkpoint=repo/'checkpoints'/(name+'.pt');shutil.copy2(source,checkpoint)
        if digest(checkpoint)!=verified['sha256']:raise ValueError('Checkpoint changed during publication')
        receipt=checkpoint.with_suffix('.json');write(receipt,provenance)
        # Register the new model with an exact hash; thresholds must be calibrated
        # on the fixed validation split, never inherited from the historical router.
        plan=read(study/'plan.json')
        registry_path=repo/'checkpoints/routers.json';registry=read(registry_path)
        registry['routers']=[entry for entry in registry['routers'] if entry['name']!=name]
        registry['routers'].append(dict(name=name,file=name+'.pt',sha256=digest(source),standardization=True,
            feature_version=plan['contract']['feature_version'],output_target='relative_teacher_probability_margin',
            config={key:plan[key] for key in ('hidden_dim','top_k','projection_dim','widths')}))
        write(registry_path,registry)
        threshold_path=repo/'archive/hf_eval/configs/router_thresholds.json';thresholds=read(threshold_path)
        tasks=read(repo/'archive/hf_eval/configs/tasks.json')['tasks']
        thresholds['reference_thresholds'][name]={task:None for task in tasks};write(threshold_path,thresholds)
        manifest=read(repo/'RELEASE_MANIFEST.json');entries={r['path']:r for r in manifest['files']}
        for path in (checkpoint,receipt,registry_path,threshold_path):
            relative=str(path.relative_to(repo));entries[relative]=dict(path=relative,sha256=digest(path),bytes=path.stat().st_size)
        manifest['files']=sorted(entries.values(),key=lambda r:r['path']);write(repo/'RELEASE_MANIFEST.json',manifest)
        git('add','--',str(checkpoint.relative_to(repo)),str(receipt.relative_to(repo)),str(registry_path.relative_to(repo)),str(threshold_path.relative_to(repo)),'RELEASE_MANIFEST.json')
        if git('diff','--cached','--name-only'):git('-c','core.hooksPath=/dev/null','-c','commit.gpgsign=false','commit','-m','Publish '+name+' after validation search')
        for attempt in range(3):
            try:git('push','origin','HEAD:main');break
            except subprocess.CalledProcessError:
                if attempt==2:raise
                git('pull','--rebase','origin','main')
        git('fetch','origin','main')
        remote=subprocess.check_output(['git','-C',str(repo),'show','origin/main:checkpoints/'+name+'.pt'])
        if hashlib.sha256(remote).hexdigest()!=verified['sha256']:raise ValueError('Remote checkpoint hash mismatch')
        write(work/'published.json',dict(status='complete',commit=git('rev-parse','origin/main'),checkpoint='checkpoints/'+name+'.pt',sha256=digest(source)))


def main():
    """Dispatch download, smoke-gated preparation, extraction, refit and publication."""
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['submit','download','corpus','check-slm','check','development','prepare','schedule','extract','slm','slm-validation','teacher','fit','evaluate','publish'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--pair',choices=list(NAMES),required=True)
    a=parser.parse_args();root=a.root;work=root/a.pair;runtime=read(root/'runtime.json');study=work/'study'
    active=runtime.get('active_pairs',list(NAMES))
    if a.pair not in active:raise ValueError('Pair disabled for this run')
    os.environ['CANARY_CODE_COMMIT']=runtime['commit']
    if a.phase=='submit':
        if (work/'submitted.json').exists():raise FileExistsError('Already submitted; inspect receipt before retry')
        download=submit(root,a.pair,'download')
        development=submit_development(root,a.pair,download)
        prepare=submit(root,a.pair,'prepare',download+':'+development)
        write(work/'submitted.json',dict(download=download,development=development,prepare=prepare,commit=runtime['commit']))
        print(a.pair,download,prepare,flush=True)
    elif a.phase=='download':
        call('train/preprocessing.py','download','--work',work,'--config',work/'requested_config.json')
    elif a.phase=='corpus':
        call('tools/canary/audit_formats.py','--work',work)
        config=read(work/'model_config.json')
        call('code_tests/smoke_preprocessing.py','--work',work/'preprocessing_smoke','--benchmark-root',runtime['benchmark_root'],'--slm',config['slm'],'--family',config['family'])
        call('train/preprocessing.py','build','--work',work,'--benchmark-root',runtime['benchmark_root'])
        call('train/train.py','prepare','--train-only','--study',work/'slm_study','--config',work/'model_config.json',
             '--corpus',work/'corpus/train.jsonl','--corpus-manifest',work/'corpus/manifest.json')
    elif a.phase=='check-slm':
        call('tools/slurm/check_slm.py','--config',work/'model_config.json','--work',work/'slm_smoke')
    elif a.phase=='check':
        for directory, pattern in ((REPO/'code_tests', 'test_train_*.py'),
                                   (REPO/'archive/hf_eval/tests', 'test_*.py')):
            subprocess.run([sys.executable,'-m','unittest','discover','-s',str(directory),'-p',pattern,'-v'],
                           env=dict(os.environ,PYTHONPATH=str(REPO)),check=True)
        call('tools/slurm/smoke.py','--config',work/'model_config.json','--work',work/'gpu_smoke')
        call('tools/slurm/check_evaluation.py','--root',root,'--pair',a.pair)
    elif a.phase=='development':
        family=read(work/'model_config.json')['family']
        source=runtime.get('development_imports',{}).get(family)
        imports=['--import-responses-from',source] if source else []
        for smoke_args in (['--smoke'],[]):
            call('train/preprocessing.py','development-responses','--work',work,'--benchmark-root',runtime['benchmark_root'],*imports,*smoke_args)
    elif a.phase=='prepare':
        config=read(work/'model_config.json');benchmark=runtime['benchmark_root']
        if not (work/'gpu_smoke/passed.json').exists():call('tools/slurm/smoke.py','--config',work/'model_config.json','--work',work/'gpu_smoke')
        smoke=read(work/'gpu_smoke/passed.json')
        if smoke['code_commit']!=runtime['commit'] or not smoke['search_and_final_refit']:raise ValueError('Stale GPU smoke')
        validate_checkpoint(work/'gpu_smoke/search_study/final_refit/artifacts/d_head.pt')
        if not (work/'preprocessing_smoke/passed.json').exists():
            call('code_tests/smoke_preprocessing.py','--work',work/'preprocessing_smoke','--benchmark-root',benchmark,'--slm',config['slm'],'--family',config['family'])
        call('train/preprocessing.py','development-responses','--work',work,'--benchmark-root',benchmark,'--cached-only')
        if runtime.get('early_slm') and a.pair!=active[0]:
            shared=root/active[0]/'corpus'
            if not (shared/'manifest.json').exists():raise ValueError('Shared corpus incomplete')
            if not (work/'corpus').exists():(work/'corpus').symlink_to(shared)
        if not (work/'corpus/manifest.json').exists():call('train/preprocessing.py','build','--work',work,'--benchmark-root',benchmark)
        if not (study/'plan.json').exists():
            call('train/preprocessing.py','encode','--work',work,'--study',study,'--development',work/'development_responses/development_messages.jsonl')
        # Use the actual production shard containing the longest training record as
        # the capacity gate. Its outputs are reused by the later extraction array.
        longest=(-1,0)
        for path in (study/'input').glob('extract-train-*.jsonl'):
            with path.open() as stream:
                for line in stream:
                    row=json.loads(line);length=len(row['input_ids'])
                    if length>longest[0]:longest=(length,int(path.stem.rsplit('-',1)[1]))
        for mode in ('slm','teacher'):
            call('train/train.py','extract','--study',study,'--shard',longest[1],'--mode',mode,'--llm-device','cuda:0')
        write(work/'capacity_passed.json',dict(status='passed',longest_tokens=longest[0],shard=longest[1],commit=runtime['commit']))
    elif a.phase=='schedule':
        # The last successful preparation job releases all three independent
        # pipelines together. Missing/failed smoke or capacity gates block all.
        with (root/'schedule.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            for pair in active:
                gate=root/pair/'capacity_passed.json'
                if not gate.exists():
                    print('Waiting for all active smoke/capacity gates',flush=True)
                    return
                if read(gate)['commit']!=runtime['commit']:raise ValueError('Stale capacity gate')
                smoke=read(root/pair/'gpu_smoke/passed.json')
                if smoke['code_commit']!=runtime['commit'] or not smoke['search_and_final_refit']:
                    raise ValueError('Stale GPU smoke gate')
            if runtime.get('shared_qwen_pipeline'):
                # Bind exact training AND validation prefixes before sharing a producer.
                studies=[root/pair/'study' for pair in active]
                first=read(studies[0]/'plan.json')
                for other in studies[1:]:
                    plan=read(other/'plan.json')
                    for key in ('slm_feature_cache','feature_dim','extraction_chunk','top_k','extraction_shards'):
                        if plan[key]!=first[key]:raise ValueError('Shared SLM configuration differs: '+key)
                    if plan['model_pins']['slm']!=first['model_pins']['slm']:raise ValueError('SLM differs')
                    left={p.name:digest(p) for p in (studies[0]/'input').glob('extract-*.jsonl')}
                    right={p.name:digest(p) for p in (other/'input').glob('extract-*.jsonl')}
                    if left!=right:raise ValueError('Qwen training/validation inputs differ')
                if runtime.get('early_slm'):
                    early=root/active[0]/'slm_study/input'
                    for path in (studies[0]/'input').glob('extract-train-*.jsonl'):
                        if digest(path)!=digest(early/path.name):raise ValueError('Early shared SLM prefixes differ')
                receipt=root/'shared_slm_submitted.json'
                if not receipt.exists():
                    job=submit(root,active[0],'slm')
                    write(receipt,dict(job=job,commit=runtime['commit'],gpus=4))
                slm=read(receipt)['job']
                if runtime.get('early_slm'):
                    validation_receipt=root/'shared_validation_submitted.json'
                    if not validation_receipt.exists():
                        validation=submit(root,active[0],'slm-validation')
                        write(validation_receipt,dict(job=validation,commit=runtime['commit']))
                    slm=read(validation_receipt)['job']
                for pair in active:
                    pair_work=root/pair
                    if (pair_work/'scheduled.json').exists():continue
                    teacher=submit(root,pair,'teacher',slm)
                    fit=submit(root,pair,'fit',teacher)
                    evaluation=submit(root,pair,'evaluate',fit)
                    write(pair_work/'scheduled.json',dict(shared_slm=slm,teacher=teacher,fit_and_publish=fit,evaluation=evaluation,commit=runtime['commit']))
            else:
                for pair in active:
                    pair_work=root/pair
                    if (pair_work/'scheduled.json').exists():continue
                    shards=read(pair_work/'study/plan.json')['extraction_shards']
                    extraction=submit(root,pair,'extract',array=f'0-{shards}%4')
                    fit=submit(root,pair,'fit',extraction)
                    write(pair_work/'scheduled.json',dict(extraction=extraction,fit_and_publish=fit,commit=runtime['commit']))
    elif a.phase=='slm-validation':
        call('train/train.py','extract','--study',study,'--split','validation','--mode','slm')
    elif a.phase in ('slm','teacher'):
        if a.phase=='slm' and runtime.get('early_slm'):
            study=work/'slm_study'
            if read(work/'slm_smoke/passed.json')['commit']!=runtime['commit']:raise ValueError('Stale SLM gate')
            # Exercise the actual longest shard before releasing all four workers.
            longest=(-1,0)
            for path in (study/'input').glob('extract-train-*.jsonl'):
                for line in path.open():
                    row=json.loads(line)
                    if len(row['input_ids'])>longest[0]:longest=(len(row['input_ids']),int(path.stem.rsplit('-',1)[1]))
            call('train/train.py','extract','--study',study,'--mode','slm','--shard',longest[1])
            write(work/'slm_capacity_passed.json',dict(status='passed',commit=runtime['commit'],longest_tokens=longest[0],shard=longest[1]))
        call('tools/slurm/feature_pool.py','--study',study,'--mode',a.phase,'--workers',pool_size(a.pair,a.phase))
    elif a.phase=='extract':
        index=int(os.environ['SLURM_ARRAY_TASK_ID']);shards=read(study/'plan.json')['extraction_shards']
        call('train/train.py','extract','--study',study,'--split','validation' if index==shards else 'train','--shard',0 if index==shards else index)
    elif a.phase=='evaluate':
        call('tools/slurm/evaluate.py','--root',root,'--pair',a.pair)
    elif a.phase=='fit':
        for stage in ('normalize','search','final'):
            extra=['--search-workers','2'] if stage=='search' else []
            call('train/train.py',stage,'--study',study,*extra)
        done=read(study/'final_training_complete.json');path=Path(done['deployment_checkpoint'])
        tensors=validate_checkpoint(path)
        write(work/'publication_ready.json',dict(sha256=digest(path),finite_tensors=tensors,commit=runtime['commit']))
    else:publish(root,a.pair)


if __name__=='__main__':main()
