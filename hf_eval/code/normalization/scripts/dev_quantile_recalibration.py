"""Reuse development rollouts, verify score quantiles, and rerun two benchmarks."""
from portable_paths import portable_text
import argparse
import copy
import csv
import json
from pathlib import Path
import shutil
import subprocess

from comb_jellies.data import read_jsonl, sha256
from scripts.run_comb_jellies_persistent import atomic_json

METHOD = 'dev_cached_quantile_then_verify_v1'
NAME = 'canary_local'
TASKS = ['humaneval', 'ifeval']
WORK = Path(portable_text('__CANARY_WORK__'))


def search(measure, reference_threshold, target=.15, tolerance=.02, verifications=2, emit=None):
    from scripts.quantile_calibration import score_threshold
    if verifications not in (1, 2):
        raise ValueError('Allow at most two new quantile verification passes')
    measured = {}; history = []; proposals = []
    def run(theta, phase):
        result = measure(theta, phase)
        assert result['threshold'] == theta
        assert len(result['scores']) == result['tokens'] > 0
        assert result['fraction'] == result['llm']/result['tokens']
        measured[theta] = result
        history.append({k:v for k,v in result.items() if k != 'scores'} | dict(phase=phase))
        return result
    current = run(reference_threshold, 'reuse_or_complete_development_reference')
    reason = 'verification_budget_exhausted'
    if abs(current['fraction']-target) <= tolerance+1e-12:
        reason = 'cached_or_completed_reference_within_tolerance'
    else:
        for i in range(verifications):
            proposal = score_threshold(current['scores'], target)
            theta = proposal['threshold']
            if any(abs(theta-t) <= 1e-12 for t in measured):
                reason = 'repeated_quantile'; break
            proposals.append(dict(iteration=i+1, **proposal))
            current = run(theta, f'quantile_verification_{i+1}')
            if emit: emit(history, proposals)
            if abs(current['fraction']-target) <= tolerance+1e-12:
                reason = 'within_tolerance'; break
    best = min(measured.values(), key=lambda r:abs(r['fraction']-target))
    if emit: emit(history, proposals)
    return dict(**{k:v for k,v in best.items() if k != 'scores'}, history=history, proposals=proposals,
        within_tolerance=abs(best['fraction']-target) <= tolerance+1e-12, stop_reason=reason,
        unique_generation_passes=len(measured), verification_count=len(proposals),
        acceptance_metric='raw_llm_tokens_divided_by_generated_tokens',
        note='Measured passes may be fully or partially reused. At most two quantile proposals; no test scores or grades.')


def calibrate(study, plan, index):
    from scripts.quantile_calibration import calibrate as base_calibrate
    return base_calibrate(study, plan, index, search_fn=search)


def cached_candidates(source, task, policy):
    plan = json.loads((source/'plan.json').read_text())
    rows = list(read_jsonl(source/f'input/{task}/calibration.jsonl'))
    ids = {r['id'] for r in rows}
    assert len(ids) == len(rows) == 40
    candidates = []
    for folder in (source/f'artifacts/quantile_calibration/{task}/{policy}').glob('theta-*'):
        meta = json.loads((folder/'metadata.json').read_text())
        assert meta['contract'] == plan['contract'] and meta['checkpoint_sha256'] == plan['checkpoint_sha256']
        files = [folder/f'{row["id"]}.json' for row in rows if (folder/f'{row["id"]}.json').exists()]
        records = [json.loads(f.read_text()) for f in files]
        if not records: continue
        theta = meta['threshold']
        for r in records:
            assert r['threshold'] == theta and r['uses_gold'] is False
            assert r['task'] == task and r['policy'] == policy
            assert len(r['scores']) == r['num_tokens']
            assert r['llm_choices'] == sum(s >= theta for s in r['scores'])
        tokens = sum(r['num_tokens'] for r in records)
        cost = sum(r['llm_choices'] for r in records)
        candidates.append(dict(threshold=theta, questions=len(records), fraction=cost/tokens,
            tokens=tokens, folder=str(folder), complete=len(records)==len(rows)))
    if not candidates: raise ValueError(f'No independent development cache: {source}/{task}/{policy}')
    complete = [c for c in candidates if c['complete']]
    # Never choose a partial cache by its biased completed-question fraction.
    selected = min(complete, key=lambda c:abs(c['fraction']-.15)) if complete else max(candidates,key=lambda c:c['questions'])
    return candidates, selected


def prepare(root):
    controller = root/'results'/NAME
    if (controller/'plan.json').exists(): return controller
    previous = root/'results/canary_local'
    prior_plan = json.loads((previous/'plan.json').read_text())
    assert json.loads((previous/'report.json').read_text())['status'] == 'complete'
    controller.mkdir(parents=True, exist_ok=True)
    code = controller/'code_snapshot'; physical = WORK/'code_snapshots'/NAME
    physical.mkdir(parents=True, exist_ok=True)
    if not code.exists(): code.symlink_to(physical,target_is_directory=True)
    shutil.copytree(Path(prior_plan['code_snapshot']),code,dirs_exist_ok=True,
        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for folder in ['scripts','comb_jellies','tests']:
        shutil.copytree(root/folder,code/folder,dirs_exist_ok=True,
            ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    code_hashes = {str(p):sha256(p) for p in code.rglob('*') if p.is_file()}
    studies = {}; audits = {}
    for kind, policies in [('old',['hard_entropy','r2r']),('expanded',['r2r'])]:
        source = root/'results'/f'canary_local{kind}'
        prior = Path(prior_plan['studies'][kind])
        sp = json.loads((source/'plan.json').read_text()); pp = json.loads((prior/'plan.json').read_text())
        assert sp['contract'] == pp['contract'] and sp['checkpoint_sha256'] == pp['checkpoint_sha256']
        study = root/'results'/f'{NAME}_{kind}'; studies[kind] = str(study)
        study.mkdir(parents=True,exist_ok=True)
        work = WORK/'training'/study.name; work.mkdir(parents=True,exist_ok=True)
        if not (study/'artifacts').exists(): (study/'artifacts').symlink_to(work,target_is_directory=True)
        shutil.copy2(prior/'artifacts/d_head.pt',work/'d_head.pt')
        plan = {k:copy.deepcopy(pp[k]) for k in ['contract','split','shards','inference_batch','environment_root']}
        plan.update(tasks=TASKS, variants=[[p,42] for p in policies], evaluation_jobs=[],
            calibration_jobs=[[t,p] for t in TASKS for p in policies],
            route_jobs=[[t,p,42,s] for t in TASKS for p in policies for s in range(plan['shards'])],
            code_snapshot=str(code), large_storage=str(work), checkpoint_sha256=sha256(work/'d_head.pt'),
            checkpoint_source=str(prior/'artifacts/d_head.pt'), calibration_method=METHOD,
            calibration_questions=40, calibration_verifications=2,target=.15,tolerance=.02,
            reference_thresholds={}, initial_thresholds=sp['initial_thresholds'],
            calibration_cache_sources=[str(source)],mcts_remains_paused=True,new_training=False,
            report_note='Same32K test prompts;40 development prompts per task. Reuse matching cached trajectories; '
                'raw15% target with13-17% acceptance. Accepted full cached results freeze immediately; otherwise '
                'actual-path85th-percentile threshold and at most2 verification passes. If still outside band, '
                'freeze closest measured development result and explicitly flag failure. No test outcomes/scores used. '
                'Development selection previously matched unlabelled test prompt and pureSLM output lengths; no weights.')
        files = [source/'plan.json', prior/'plan.json',work/'d_head.pt']
        audits[kind] = {}
        for task in TASKS:
            folder = study/f'input/{task}'; folder.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source/f'input/{task}/calibration.jsonl',folder/'calibration.jsonl')
            shutil.copy2(prior/f'input/{task}/test.jsonl',folder/'test.jsonl')
            dev=list(read_jsonl(folder/'calibration.jsonl'));test=list(read_jsonl(folder/'test.jsonl'))
            assert not ({r['id'] for r in dev}&{r['id'] for r in test})
            assert not ({r['problem'] for r in dev}&{r['problem'] for r in test})
            plan['reference_thresholds'][task] = {}
            plan['split'][task].update(calibration=40,selection='test unchanged; saved disjoint40-question development pool; raw token weighting')
            for policy in policies:
                candidates, selected = cached_candidates(source,task,policy)
                audits[kind][f'{task}/{policy}'] = dict(candidates=candidates,selected=selected)
                plan['reference_thresholds'][task][policy] = selected['threshold']
                files.extend(Path(selected['folder']).glob('*.json'))
        atomic_json(study/'cache_selection.json',audits[kind]);files.append(study/'cache_selection.json')
        files += [p for p in (study/'input').rglob('*') if p.is_file()]
        plan['artifact_sha256'] = dict(code_hashes,**{str(p):sha256(p) for p in files})
        atomic_json(study/'plan.json',plan)
    atomic_json(controller/'plan.json',dict(studies=studies,previous_report=str(previous/'report.json'),
        previous_controller=str(previous),code_snapshot=str(code),method=METHOD,
        tasks=TASKS,preserve_math500=True,target=.15,tolerance=.02))
    atomic_json(controller/'cache_selection.json',audits)
    return controller


def report(controller):
    cp=json.loads((controller/'plan.json').read_text())
    previous=json.loads(Path(cp['previous_report']).read_text())
    results=copy.deepcopy(previous['results']);calibration={}
    prior_plan=json.loads((Path(cp['previous_controller'])/'plan.json').read_text())
    for kind,path in cp['studies'].items():
        study=Path(path);plan=json.loads((study/'plan.json').read_text())
        data=json.loads((study/'report.json').read_text());assert data['status']=='complete'
        prior=Path(prior_plan['studies'][kind]); prior_child=json.loads((prior/'plan.json').read_text())
        assert plan['contract']==prior_child['contract']
        for task,policies in data['results'].items():
            assert sha256(study/f'input/{task}/test.jsonl')==sha256(prior/f'input/{task}/test.jsonl')
            for policy,m in policies.items():
                key='hard_entropy' if policy=='hard_entropy' else 'r2r_'+kind
                results[task][key]=m
                calibration[f'{task}/{key}']=data['calibration'][f'{task}/{policy}']
    rows=[]
    for task,policies in results.items():
        for policy,m in policies.items():
            c=calibration.get(f'{task}/{policy}',{})
            rows.append(dict(task=task,policy=policy,
                **{k:m[k] for k in ['questions','accuracy','mean_llm_choices','actual_llm_fraction']},
                development_fraction=c.get('fraction'),development_within_tolerance=c.get('within_tolerance'),
                threshold=c.get('threshold')))
    atomic_json(controller/'report.json',dict(status='complete',results=results,calibration=calibration,
        sources=cp['studies'],reused_math_and_baselines=cp['previous_report'],
        note='HumanEval/IFEval development-calibrated; MATH retains previous golden30 calibration. '
            'Raw development13-17% acceptance does not guarantee test15%; unsuccessful calibration flagged.'))
    with (controller/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def submit(controller):
    cp=json.loads((controller/'plan.json').read_text());code=Path(cp['code_snapshot'])
    receipt=controller/'jobs.json';jobs=json.loads(receipt.read_text()) if receipt.exists() else {}
    logs=WORK/'logs';logs.mkdir(parents=True,exist_ok=True)
    def job(key,stage,study,dependency=None,array=None,gpu=True):
        if key in jobs:return jobs[key]
        cmd=['sbatch','--parsable','--account=local','--partition='+('accel' if gpu else 'small'),
            '--cpus-per-task='+('8' if gpu else '4'),'--mem='+('80G' if gpu else '16G'),
            '--time='+('48:00:00' if gpu else '04:00:00'),'--job-name=cj-devq-'+key,
            f'--output={logs}/cj-devq-{key}-%A_%a.out',f'--error={logs}/cj-devq-{key}-%A_%a.err']
        if gpu:cmd+=['--gpus=1']
        if dependency:cmd+=['--dependency=afterok:'+dependency]
        if array:cmd+=['--array='+array]
        cmd += [str(code/'scripts/dev_quantile_stage.sh'),stage,str(study),str(code)]
        jobs[key]=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        atomic_json(receipt,jobs);print(key,jobs[key],flush=True)
        return jobs[key]
    smoke=job('smoke','smoke',controller,gpu=False)
    reports=[]
    for kind,path in cp['studies'].items():
        study=Path(path);p=json.loads((study/'plan.json').read_text());routes={t:[] for t in TASKS}
        for i,(task,policy) in enumerate(p['calibration_jobs']):
            cal=job(f'{kind}-cal-{i}','calibrate',study,smoke,f'{i}-{i}')
            indices=[j for j,row in enumerate(p['route_jobs']) if row[:2]==[task,policy]]
            route=job(f'{kind}-route-{i}','route',study,cal,','.join(map(str,indices))+'%2')
            routes[task].append(route)
        grades=[]
        for i,task in enumerate(TASKS):
            grades.append(job(f'{kind}-grade-{i}','grade',study,':'.join(routes[task]),f'{i}-{i}',gpu=False))
        reports.append(job(kind+'-report','report',study,':'.join(grades),gpu=False))
    job('combined','combined',controller,':'.join(reports),gpu=False)
    return jobs


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['launch','combined'])
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--study',type=Path)
    a=p.parse_args()
    if a.stage=='launch':print(json.dumps(submit(prepare(a.root.resolve())),indent=2))
    else:report(a.study)
