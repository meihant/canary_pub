"""Binary disagreement diagnostics for the Native Margin Three validation set."""

import numpy as np


def ranking_metrics(probabilities, labels):
    scores = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=bool)
    positives, negatives = int(y.sum()), int((~y).sum())
    if not positives or not negatives:
        return {"roc_auc": None, "average_precision": None}
    order = np.argsort(-scores, kind="stable")
    scores, y = scores[order], y[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    tp = np.cumsum(y)[ends].astype(float)
    fp = (ends + 1) - tp
    tpr, fpr = np.r_[0.0, tp / positives], np.r_[0.0, fp / negatives]
    auc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * 0.5)
    ap = np.sum(np.diff(np.r_[0.0, tp / positives]) * tp / (ends + 1))
    return {"roc_auc": float(auc), "average_precision": float(ap)}


def metrics(logits, labels, threshold=0.5):
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels, dtype=bool)
    if z.ndim != 1 or z.shape != y.shape or not len(z) or not np.isfinite(z).all():
        raise ValueError("Invalid classifier data")
    p = 1 / (1 + np.exp(-np.clip(z, -700, 700)))
    pred = p >= threshold
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())
    prevalence = float(y.mean())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return dict(
        states=len(z),
        positive_class="different_token",
        disagreement_fraction=prevalence,
        accuracy=float((pred == y).mean()),
        always_agree_accuracy=1 - prevalence,
        bce=float((np.logaddexp(0, z) - y * z).mean()),
        brier=float(((p - y) ** 2).mean()),
        precision=precision,
        recall=recall,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        threshold=float(threshold),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        balanced_accuracy=0.5 * (recall + (tn / (tn + fp) if tn + fp else 0.0)),
        **ranking_metrics(z, y),
    )


def probability(logits):
    z = np.asarray(logits, dtype=float)
    if z.ndim != 1 or not len(z) or not np.isfinite(z).all():
        raise ValueError("Expected finite nonempty logits")
    return 1 / (1 + np.exp(-np.clip(z, -700, 700)))


def budget_threshold(logits, budget=0.15):
    """Closest feasible selection count; never split ties or use true labels."""
    if not 0 < budget < 1:
        raise ValueError("Invalid budget")
    scores = np.sort(probability(logits))[::-1]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    counts = np.r_[0, ends + 1]
    thresholds = np.r_[np.nextafter(scores[0], np.inf), scores[ends]]
    # In equal-distance ties choose the smaller selected count.
    best = int(np.argmin(np.abs(counts - budget * len(scores))))
    return float(thresholds[best])


def class_metrics(logits, labels, threshold=0.5):
    m = metrics(logits, labels, threshold)
    tp, fp, fn, tn = (m[k] for k in ("tp", "fp", "fn", "tn"))

    def div(a, b):
        return a / b if b else 0.0

    agree = dict(
        precision=div(tn, tn + fn),
        recall=div(tn, tn + fp),
        f1=div(2 * tn, 2 * tn + fn + fp),
    )
    disagree = dict(precision=m["precision"], recall=m["recall"], f1=m["f1"])
    m.update(
        by_class=dict(agree=agree, disagree=disagree),
        agree_f1=agree["f1"],
        disagree_f1=disagree["f1"],
        macro_f1=(agree["f1"] + disagree["f1"]) / 2,
        selection_fraction=(tp + fp) / m["states"],
    )
    return m


def summarize(logits, labels, budget=0.15, threshold=None):
    if threshold is None:
        threshold = budget_threshold(logits, budget)
    return dict(
        target_budget=budget,
        budget_threshold=threshold,
        at_budget=class_metrics(logits, labels, threshold),
        at_half=class_metrics(logits, labels, 0.5),
    )
