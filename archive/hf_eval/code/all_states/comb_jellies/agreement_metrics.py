"""Agreement-classifier metrics; tied scores are evaluated as a single group."""
import numpy as np


def ranking_metrics(probabilities, labels):
    scores = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=bool)
    positives, negatives = int(y.sum()), int((~y).sum())
    if not positives or not negatives:
        return {'roc_auc': None, 'average_precision': None}
    order = np.argsort(-scores, kind='stable')
    scores, y = scores[order], y[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores)-1]
    tp = np.cumsum(y)[ends].astype(float)
    fp = (ends+1)-tp
    tpr, fpr = np.r_[0., tp/positives], np.r_[0., fp/negatives]
    auc = np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])*.5)
    ap = np.sum(np.diff(np.r_[0., tp/positives]) * tp/(ends+1))
    return {'roc_auc': float(auc), 'average_precision': float(ap)}


def gate_metrics(probabilities, labels, threshold):
    p, y = np.asarray(probabilities), np.asarray(labels, dtype=bool)
    gate = p >= threshold
    tp, fp = int((gate & y).sum()), int((gate & ~y).sum())
    na, nd = int(y.sum()), int((~y).sum())
    return dict(threshold=float(threshold), accepted=int(gate.sum()),
                coverage=float(gate.mean()), precision=tp/(tp+fp) if tp+fp else None,
                agreement_recall=tp/na if na else None,
                false_agreement_rate_on_disagreements=fp/nd if nd else None,
                true_agreement_accepted=tp, disagreements_incorrectly_accepted=fp)


def precision_gate(probabilities, labels, *, target=.95, min_accepted=100):
    """Maximum validation coverage with empirical precision >= target.

    This is an internal threshold-selection statistic, not a precision guarantee.
    Never split tied scores to fabricate an achievable threshold.
    """
    p, y = np.asarray(probabilities), np.asarray(labels, dtype=bool)
    order = np.argsort(-p, kind='stable')
    scores, truth = p[order], y[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores)-1]
    counts = ends+1
    precision = np.cumsum(truth)[ends]/counts
    eligible = np.flatnonzero((precision >= target) & (counts >= min_accepted))
    if not len(eligible):
        return dict(available=False, target_precision=target, min_accepted=min_accepted,
                    threshold=None, coverage=0., precision=None, accepted=0)
    threshold = float(scores[ends[eligible[-1]]])
    return dict(available=True, target_precision=target, min_accepted=min_accepted,
                **gate_metrics(p, y, threshold))


def classifier_metrics(logits, labels):
    z, y = np.asarray(logits, dtype=float), np.asarray(labels, dtype=bool)
    if z.ndim != 1 or y.shape != z.shape or not len(z) or not np.isfinite(z).all():
        raise ValueError('Invalid classifier predictions')
    p = 1./(1.+np.exp(-np.clip(z, -700, 700)))
    prior = float(y.mean())
    entropy = -(prior*np.log(max(prior,1e-15))+(1-prior)*np.log(max(1-prior,1e-15)))
    bce = float(np.mean(np.logaddexp(0,z)-y*z))
    return dict(states=len(y), agreement_states=int(y.sum()), disagreement_states=int((~y).sum()),
                agreement_prior=prior, bce=bce, constant_prior_bce=float(entropy),
                bce_gain_over_constant=float(entropy-bce), brier=float(np.mean((p-y)**2)),
                accuracy_at_half=float(np.mean((p >= .5)==y)),
                # Rank logits directly: sigmoid can round extreme scores to 0/1
                # and introduce artificial ties in an overconfident classifier.
                agreement_ranking=ranking_metrics(z,y), disagreement_ranking=ranking_metrics(-z,~y),
                agreement_probability_mean=float(p[y].mean()) if y.any() else None,
                disagreement_probability_mean=float(p[~y].mean()) if (~y).any() else None,
                probability_quantiles=np.quantile(p,[0,.1,.5,.9,1]).tolist(),
                thresholds={str(t):gate_metrics(p,y,t) for t in (.5,.9)},
                precision95_gate=precision_gate(p,y))
