"""Bounded fixed-threshold calibration using only 40 independent prompts."""
import math

from scripts.quantile_calibration import score_threshold

METHOD = 'fixed40_damped_on_policy_v1'


def search(measure, reference_threshold, target=.15, tolerance=.01,
           verifications=7, emit=None, policy='r2r'):
    if not 1 <= verifications <= 7:
        raise ValueError('At most eight full calibration passes')
    history, proposals, measured = [], [], []
    def rate(item):return item.get('objective_fraction', item['fraction'])
    def quantile_for(item):
        if 'score_weights' not in item:return score_threshold(item['scores'],target)['threshold']
        import numpy as np
        scores=np.asarray(item['scores']);weights=np.asarray(item['score_weights'])
        assert scores.shape==weights.shape and np.all(weights>0)
        order=np.argsort(-scores,kind='stable');values=scores[order]
        ends=np.r_[np.flatnonzero(values[:-1]!=values[1:]),len(values)-1]
        counts=np.r_[0.,np.cumsum(weights[order])[ends]]
        choices=np.r_[np.nextafter(values[0],np.inf),values[ends]]
        return float(choices[np.argmin(abs(counts-target*weights.sum()))])
    def transform(t):
        if policy != 'r2r':return t
        p = max(1e-7, min(1-1e-7, t))
        return math.log(p/(1-p))
    def inverse(x):
        if policy != 'r2r':return max(0., x)
        return 1/(1+math.exp(-max(-16., min(16., x))))
    def visited(t):return any(abs(t-r['threshold']) < 1e-10 for r in measured)
    theta = reference_threshold
    reason = 'generation_budget_exhausted'
    for iteration in range(1 + verifications):
        phase = 'initial_full40' if iteration == 0 else f'correction_{iteration}'
        current = measure(theta, phase)
        assert current['threshold'] == theta
        assert len(current['scores']) == current['tokens'] > 0
        assert current['fraction'] == current['llm']/current['tokens']
        measured.append(current)
        history.append({k:v for k,v in current.items() if k not in ('scores','score_weights')} | dict(phase=phase))
        if emit:emit(history, proposals)
        if abs(rate(current)-target) <= tolerance:
            reason = 'within_tolerance';break
        if iteration == verifications:break
        best = min(measured, key=lambda r:abs(rate(r)-target))
        quantile = quantile_for(best)
        lo = [r for r in measured if rate(r) > target]
        hi = [r for r in measured if rate(r) < target]
        brackets = [(a,b) for a in lo for b in hi if a['threshold'] < b['threshold']]
        if brackets:
            a,b = min(brackets, key=lambda ab:transform(ab[1]['threshold'])-transform(ab[0]['threshold']))
            left,right = transform(a['threshold']),transform(b['threshold'])
            fraction = (rate(a)-target)/(rate(a)-rate(b))
            fraction = max(.2, min(.8, fraction))
            candidate = inverse(left + fraction*(right-left))
            rule = 'local_observed_bracket_safeguarded_secant'
        elif iteration == 0:
            candidate = quantile
            rule = 'initial_85th_percentile'
        else:
            direction = 1 if rate(best) > target else -1
            limit = .75 if policy == 'r2r' else .25
            delta = .5*(transform(quantile)-transform(best['threshold']))
            delta = direction*max(.02*limit, min(limit, abs(delta)))
            candidate = inverse(transform(best['threshold']) + delta)
            rule = 'damped_score_quantile_with_actual_count_feedback'
        if visited(candidate):
            direction = 1 if rate(best) > target else -1
            span = .2 if policy == 'r2r' else .05
            candidates = [inverse(transform(best['threshold'])+direction*span*factor)
                          for factor in [1., .5, 2., .25, 4.]]
            candidate = next((t for t in candidates if not visited(t)), None)
            rule = 'unvisited_local_fallback'
        if candidate is None:
            reason = 'no_new_threshold';break
        proposals.append(dict(iteration=iteration,threshold=candidate,rule=rule,
                              source_threshold=best['threshold'],source_fraction=rate(best)))
        theta = candidate
    best = min(measured, key=lambda r:abs(rate(r)-target))
    return dict(**{k:v for k,v in best.items() if k not in ('scores','score_weights')},history=history,proposals=proposals,
        stop_reason=reason,within_tolerance=abs(rate(best)-target)<=tolerance,
        unique_generation_passes=len(measured),verification_count=len(measured),
        fixed_threshold=True,monotonicity_assumed=False)


def calibrate(study, plan, index):
    from scripts.quantile_calibration import calibrate as run
    policy=plan['calibration_jobs'][index][1]
    assert plan['calibration_questions']==40 and plan['tolerance']==.01
    return run(study,plan,index,search_fn=lambda *args:search(*args,policy=policy))
