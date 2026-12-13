"""Disagreement-positive metrics; thresholds calibrated without reading labels."""
import numpy as np
from .disagreement_head import metrics


def probability(logits):
    z=np.asarray(logits,dtype=float)
    if z.ndim!=1 or not len(z) or not np.isfinite(z).all():
        raise ValueError('Expected finite nonempty logits')
    return 1/(1+np.exp(-np.clip(z,-700,700)))


def budget_threshold(logits,budget=.15):
    """Closest feasible selection count; never split ties or use true labels."""
    if not 0<budget<1:raise ValueError('Invalid budget')
    scores=np.sort(probability(logits))[::-1]
    ends=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(scores)-1]
    counts=np.r_[0,ends+1]
    thresholds=np.r_[np.nextafter(scores[0],np.inf),scores[ends]]
    # In equal-distance ties choose the smaller selected count.
    best=int(np.argmin(np.abs(counts-budget*len(scores))))
    return float(thresholds[best])


def class_metrics(logits,labels,threshold=.5):
    m=metrics(logits,labels,threshold)
    tp,fp,fn,tn=(m[k] for k in ('tp','fp','fn','tn'))
    def div(a,b):return a/b if b else 0.
    agree=dict(precision=div(tn,tn+fn),recall=div(tn,tn+fp),f1=div(2*tn,2*tn+fn+fp))
    disagree=dict(precision=m['precision'],recall=m['recall'],f1=m['f1'])
    m.update(by_class=dict(agree=agree,disagree=disagree),
        agree_f1=agree['f1'],disagree_f1=disagree['f1'],macro_f1=(agree['f1']+disagree['f1'])/2,
        selection_fraction=(tp+fp)/m['states'])
    return m


def summarize(logits,labels,budget=.15,threshold=None):
    if threshold is None:threshold=budget_threshold(logits,budget)
    return dict(target_budget=budget,budget_threshold=threshold,
        at_budget=class_metrics(logits,labels,threshold),at_half=class_metrics(logits,labels,.5))
