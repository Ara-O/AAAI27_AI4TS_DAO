"""Metrics shared by the post-hoc baselines (logit_adjust.py, tau_norm.py)."""
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def fast_macro_f1(y, pred, num_classes):
    """Macro-F1 for the tuning loops. Same value as sklearn's default: the mean runs over the
    classes present in y or pred, and a class with no true positives scores 0."""
    cm = np.bincount(y * num_classes + pred, minlength=num_classes ** 2).reshape(num_classes, -1)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    present = denom > 0
    return float((2 * tp[present] / denom[present]).mean())


def evaluate_logits(logits, y, num_classes):
    """Metrics for one set of (possibly adjusted) logits, computed the way train.evaluate does.

    AUC is scored on the softmax of the logits it is given. Softmax renormalises, so an
    adjustment can move one-vs-rest AUC even though it is a per-class shift.
    """
    pred = logits.argmax(1)
    labels = np.unique(np.concatenate([y, pred]))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y, pred, labels=labels, average="macro", zero_division=0)
    _, _, pc_f1, _ = precision_recall_fscore_support(
        y, pred, labels=list(range(num_classes)), average=None, zero_division=0)

    probs = softmax(logits)
    aucs = [roc_auc_score(y == c, probs[:, c]) for c in range(num_classes) if np.any(y == c)]

    return {"accuracy": float((pred == y).mean()), "macro_precision": float(prec),
            "macro_recall": float(rec), "macro_f1": float(f1),
            "macro_auc_ovr": float(np.mean(aucs)), "per_class_f1": pc_f1}
