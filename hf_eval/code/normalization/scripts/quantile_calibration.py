"""One score-collection pass, then at most three on-policy verification passes."""
import argparse
import hashlib
import json
from pathlib import Path


METHOD = 'score_quantile_then_bounded_on_policy_verification_v1'


def settings():
    return dict(calibration_method=METHOD, calibration_questions=10,
                calibration_verifications=3, target=.15, tolerance=.02)


def score_threshold(scores, target=.15):
    """Empirical upper-tail quantile; deterministic >= selection cannot split ties."""
    import numpy as np
    values=np.asarray(scores,dtype=float)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all() or not 0<target<1:
        raise ValueError('Invalid scores or selection target')
    values=np.sort(values)[::-1]
    ends=np.r_[np.flatnonzero(values[:-1]!=values[1:]),len(values)-1]
    counts=np.r_[0,ends+1]
    thresholds=np.r_[np.nextafter(values[0],np.inf),values[ends]]
    best=int(np.argmin(np.abs(counts-target*len(values))))
    # Use an interior point in a score gap where possible; same empirical count.
    threshold=float(thresholds[best]); count=int(counts[best])
    if 0<count<len(values):threshold=float(values[count]+(values[count-1]-values[count])/2)
    return dict(threshold=threshold, fraction=count/len(values), states=len(values),
                target=target, quantile=1-target, tie_rule='closest feasible count, lower count on equal distance')


def search(measure, reference_threshold, target=.15, tolerance=.02, verifications=3, emit=None):
    """measure returns scores+observed count fraction; never assume monotonicity."""
    if not 1<=verifications<=3:raise ValueError('At most three verification passes')
    history=[];measured={};proposals=[]
    def run(theta,phase):
        if theta not in measured:
            item=measure(theta,phase)
            assert item['threshold']==theta and len(item['scores'])==item['tokens']
            assert item['tokens']>0 and item['fraction']==item['llm']/item['tokens']
            measured[theta]=item
            history.append({k:v for k,v in item.items() if k!='scores'} | dict(phase=phase))
        return measured[theta]
    reference=run(reference_threshold,'score_collection')
    current=reference;verified=[];reason='verification_budget_exhausted'
    for iteration in range(verifications):
        proposal=score_threshold(current['scores'],target)
        theta=proposal['threshold']
        if any(abs(theta-v['threshold'])<=1e-12 for v in verified):
            # One offline alternative using only the already collected independent
            # calibration scores; no new rollout just to search a threshold.
            proposal=score_threshold([s for v in measured.values() for s in v['scores']],target)
            theta=proposal['threshold'];proposal['score_pool']='pooled_measured_calibration_paths'
            if any(abs(theta-v['threshold'])<=1e-12 for v in verified):
                reason='repeated_quantile';break
        proposals.append(dict(iteration=iteration,**proposal))
        current=run(theta,f'verification_{iteration+1}');verified.append(current)
        if emit:emit(history,proposals)
        if abs(current['fraction']-target)<=tolerance:
            reason='within_tolerance';break
    assert verified
    best=min(verified,key=lambda h:abs(h['fraction']-target))
    return dict(**{k:v for k,v in best.items() if k!='scores'},history=history,proposals=proposals,
                stop_reason=reason,within_tolerance=abs(best['fraction']-target)<=tolerance,
                unique_generation_passes=len(measured),verification_count=len(verified))


def calibrate(study,plan,index,search_fn=None):
    from comb_jellies.data import read_jsonl,sha256
    from scripts.cross_task_pilot import environment,generate,parallel,metadata
    from scripts.run_comb_jellies_persistent import atomic_json
    from comb_jellies.fixed_slots import execution_for, LEGACY_EXECUTION
    execution=execution_for(plan)
    task,policy=plan['calibration_jobs'][index]
    dest=study/f'calibration/{task}/{policy}/result.json'
    if dest.exists():
        if json.loads(dest.read_text()).get('inference_execution') != execution:
            raise ValueError('Calibration execution changed; create a new study')
        return
    source=study/f'input/{task}/calibration.jsonl'
    population=list(read_jsonl(source))
    rows=[{k:r[k] for k in ('id','task','problem')} for r in population[:plan.get('calibration_questions',10)]]
    assert rows and len({r['id'] for r in rows})==len(rows)
    meta=dict(contract=plan['contract'],input_sha256=sha256(source),checkpoint_sha256=plan['checkpoint_sha256'],
        task=task,policy=policy,target=plan['target'],tolerance=plan.get('tolerance',.02),uses_gold=False,
        method=plan.get('calibration_method',METHOD),questions=len(rows),population_questions=len(population),
        calibration_subset_ids=[r['id'] for r in rows],subset_sha256=hashlib.sha256(
            json.dumps(rows,sort_keys=True).encode()).hexdigest(),selection_rule='first entries of frozen shuffled independent calibration pool',
        maximum_unique_generation_passes=1+plan.get('calibration_verifications',3))
    meta['inference_execution']=execution
    if plan.get('calibration_question_weights'):
        meta['length_matching']=plan['length_matching']
        meta['acceptance_metric']='length_weighted_llm_token_fraction'
    if plan.get('calibration_ratio_metric')=='macro':
        assert not plan.get('calibration_question_weights')
        meta['acceptance_metric']='mean_per_question_llm_choices_divided_by_output_tokens'
        meta['score_weighting']='each question has total weight1; each token weight1/output_length'
    metadata(study/f'calibration/{task}/{policy}/metadata.json',meta)
    env=None;head=None
    def measure(theta,phase):
        nonlocal env,head
        key=hashlib.sha256(repr(theta).encode()).hexdigest()[:20]
        folder=study/f'artifacts/quantile_calibration/{task}/{policy}/theta-{key}'
        metadata(folder/'metadata.json',dict(**meta,threshold=theta))
        # Reuse only identical independent prompts, checkpoint, decoder, and threshold.
        # Counts-only legacy caches cannot supply score quantiles and are not reused.
        for donor in plan.get('calibration_cache_sources',[]):
            if execution['mode']!=LEGACY_EXECUTION:
                raise ValueError('Fixed-slot calibration must replay its own ordered population; donor reuse disabled')
            donor=Path(donor)
            donor_plan=json.loads((donor/'plan.json').read_text())
            assert donor_plan['contract']==plan['contract']
            assert donor_plan['checkpoint_sha256']==plan['checkpoint_sha256']
            assert sha256(donor/'artifacts/d_head.pt')==plan['checkpoint_sha256']
            donor_rows={r['id']:{k:r[k] for k in ('id','task','problem')}
                        for r in read_jsonl(donor/f'input/{task}/calibration.jsonl')}
            source_folder=donor/f'artifacts/quantile_calibration/{task}/{policy}/theta-{key}'
            source_meta=source_folder/'metadata.json'
            if not source_meta.exists():continue
            saved_meta=json.loads(source_meta.read_text())
            assert saved_meta['contract']==plan['contract'] and saved_meta['threshold']==theta
            assert saved_meta['checkpoint_sha256']==plan['checkpoint_sha256']
            for row in rows:
                dest_record=folder/f'{row["id"]}.json';src=source_folder/dest_record.name
                if dest_record.exists() or not src.exists():continue
                assert donor_rows[row['id']]==row
                record=json.loads(src.read_text())
                assert record['threshold']==theta and record['uses_gold'] is False
                assert len(record['scores'])==record['num_tokens']
                assert record['llm_choices']==sum(s>=theta for s in record['scores'])
                atomic_json(dest_record,dict(record,reused_source=str(src),reused_source_sha256=sha256(src)))
        pending=[r for r in rows if not (folder/f'{r["id"]}.json').exists()]
        if pending and execution['mode']!=LEGACY_EXECUTION:pending=rows
        if pending:
            if env is None:
                env=environment(plan)
                if policy=='r2r':
                    from comb_jellies.routing_head_runtime import load
                    head,_=load(study,plan,env)
            # Same decoder as evaluation. Keep score traces, discard answer text;
            # no verifier or test trajectory is involved in threshold selection.
            for record in parallel(env,pending,lambda row:generate(env,row,policy,threshold=theta,head=head),batch=plan['inference_batch']):
                keep={k:record[k] for k in ('id','task','policy','seed','threshold','num_tokens','llm_choices','uses_gold',
                                           'scores','finish_reason','prompt_tokens','seconds')}
                keep['inference_execution']=execution
                if 'fixed_slot' in record:keep['fixed_slot']=record['fixed_slot']
                saved=folder/f'{record["id"]}.json'
                if saved.exists() and execution['mode']!=LEGACY_EXECUTION:
                    previous=json.loads(saved.read_text())
                    for key in ('scores','num_tokens','llm_choices','fixed_slot','inference_execution'):
                        if previous.get(key)!=keep.get(key):raise ValueError(f'Calibration replay mismatch: {record["id"]} {key}')
                else:atomic_json(saved,keep)
        records=[];sources=[]
        for row in rows:
            path=folder/f'{row["id"]}.json';r=json.loads(path.read_text())
            assert r['id']==row['id'] and r['task']==task and r['policy']==policy and r['threshold']==theta
            assert r['uses_gold'] is False and r['num_tokens']==len(r['scores'])
            assert r.get('inference_execution')==execution
            assert r['llm_choices']==sum(s>=theta for s in r['scores'])
            records.append(r);sources.append(dict(path=str(path),sha256=sha256(path)))
        n=sum(r['num_tokens'] for r in records);cost=sum(r['llm_choices'] for r in records)
        result=dict(threshold=theta,tokens=n,llm=cost,fraction=cost/n,
                    scores=[s for r in records for s in r['scores']],count_sources=sources)
        if plan.get('calibration_ratio_metric')=='macro':
            from scripts.macro_ratio_calibration import macro_fraction
            macro=macro_fraction(records)
            result.update(macro_fraction=macro,objective_fraction=macro,
                score_weights=[1/r['num_tokens'] for r in records for _ in r['scores']],
                per_question_counts=[dict(id=r['id'],num_tokens=r['num_tokens'],llm_choices=r['llm_choices'],
                    llm_fraction=r['llm_choices']/r['num_tokens']) for r in records])
        weights=plan.get('calibration_question_weights',{}).get(task)
        if weights:
            assert set(weights)=={r['id'] for r in rows}
            weighted_tokens=sum(weights[r['id']]*r['num_tokens'] for r in records)
            weighted_llm=sum(weights[r['id']]*r['llm_choices'] for r in records)
            result.update(objective_fraction=weighted_llm/weighted_tokens,
                weighted_tokens=weighted_tokens,weighted_llm=weighted_llm,
                score_weights=[weights[r['id']] for r in records for _ in r['scores']])
        print(json.dumps(dict(event='quantile_calibration',task=task,policy=policy,phase=phase,
                              threshold=theta,fraction=cost/n,objective_fraction=result.get('objective_fraction',cost/n),tokens=n)),flush=True)
        return result
    def progress(history,proposals):
        atomic_json(study/f'calibration/{task}/{policy}/progress.json',dict(method=plan.get('calibration_method',METHOD),history=history,proposals=proposals,uses_gold=False))
    try:
        initial=plan.get('reference_thresholds',{}).get(task,{}).get(policy,plan['initial_thresholds'][policy])
        result=(search_fn or search)(measure,initial,plan['target'],plan.get('tolerance',.02),plan.get('calibration_verifications',3),progress)
        atomic_json(dest,{**meta,**result})
    finally:
        if env is not None:env.broker.close()


if __name__=='__main__':
    from scripts.gsm8k_official_baselines import verify
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--index',type=int,default=0)
    a=p.parse_args();calibrate(a.study,verify(a.study),a.index)
