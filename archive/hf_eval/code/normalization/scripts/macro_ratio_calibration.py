"""Equal-question routing budget; long answers cannot dominate calibration."""
import math

METHOD='question_macro_ratio_quantile_v1'


def macro_fraction(records):
    if not records:raise ValueError('No questions')
    values=[]
    for r in records:
        n,c=r['num_tokens'],r['llm_choices']
        if n<=0 or not 0<=c<=n:raise ValueError('Invalid counts')
        values.append(c/n)
    return math.fsum(values)/len(values)


def weighted_threshold(scores,weights,target=.15):
    import numpy as np
    values=np.asarray(scores,dtype=float);weights=np.asarray(weights,dtype=float)
    if (values.ndim!=1 or not len(values) or values.shape!=weights.shape or
        not np.isfinite(values).all() or not np.isfinite(weights).all() or
        not np.all(weights>0) or not 0<target<1):raise ValueError('Invalid weighted scores')
    order=np.argsort(-values,kind='stable');values=values[order]
    mass=np.cumsum(weights[order]);ends=np.r_[np.flatnonzero(values[:-1]!=values[1:]),len(values)-1]
    counts=np.r_[0.,mass[ends]];thresholds=np.r_[np.nextafter(values[0],np.inf),values[ends]]
    best=int(np.argmin(abs(counts-target*mass[-1])))
    threshold=float(thresholds[best]);count=0 if best==0 else int(ends[best-1])+1
    if 0<count<len(values):threshold=float(values[count]+(values[count-1]-values[count])/2)
    return dict(threshold=threshold,estimated_macro_fraction=float(counts[best]/mass[-1]),
        target=target,weighting='each question has total weight1; each token weight1/output_length')


def search(measure,reference_threshold,target=.15,tolerance=.02,verifications=3,emit=None):
    if not 0<=verifications<=3:raise ValueError('Allow at most three corrections')
    measured={};history=[];proposals=[];theta=reference_threshold
    reason='verification_budget_exhausted'
    for iteration in range(1+verifications):
        current=measure(theta,'reference' if not iteration else f'verification_{iteration}')
        assert current['threshold']==theta and len(current['scores'])==current['tokens']>0
        assert current['fraction']==current['llm']/current['tokens']
        assert len(current['score_weights'])==current['tokens']
        assert math.isclose(current['objective_fraction'],current['macro_fraction'],abs_tol=1e-12)
        measured[theta]=current
        history.append({k:v for k,v in current.items() if k not in ('scores','score_weights')})
        if emit:emit(history,proposals)
        if abs(current['macro_fraction']-target)<=tolerance+1e-12:
            reason='within_tolerance';break
        if iteration==verifications:break
        proposal=weighted_threshold(current['scores'],current['score_weights'],target)
        theta=proposal['threshold']
        if any(abs(theta-old)<=1e-12 for old in measured):
            reason='repeated_quantile';break
        proposals.append(dict(iteration=iteration+1,**proposal))
    best=min(measured.values(),key=lambda r:abs(r['macro_fraction']-target))
    if emit:emit(history,proposals)
    return dict(**{k:v for k,v in best.items() if k not in ('scores','score_weights')},
        history=history,proposals=proposals,stop_reason=reason,
        within_tolerance=abs(best['macro_fraction']-target)<=tolerance+1e-12,
        unique_generation_passes=len(measured),verification_count=max(0,len(measured)-1),
        acceptance_metric='mean_per_question_llm_choices_divided_by_output_tokens',
        fixed_threshold=True,monotonicity_assumed=False)


def calibrate(study,plan,index):
    from scripts.quantile_calibration import calibrate as run
    assert plan['calibration_ratio_metric']=='macro'
    return run(study,plan,index,search_fn=search)
