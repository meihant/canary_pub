"""Original tie-aware ranking metrics."""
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
