"""Shared helpers for analysis/paper/. Read-only: loads finished runs from results/grid/
and analysis/mechanisms/, writes only to analysis/paper/out/.

Run from the repo root:  python analysis/paper/<script>.py
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "analysis", "mechanisms"))
import mech_utils as U  # noqa: E402

OUT = os.path.join(HERE, "out")
MECH_RUNS = os.path.join(REPO, "analysis", "mechanisms", "runs")
PAPER_RUNS = os.path.join(HERE, "runs")
STAGE1_LOGITS = os.path.join(REPO, "analysis", "mechanisms", "out", "stage1_logits")
LA_GRID = np.arange(0.0, 3.0001, 0.25)      # as analysis/posthoc_adjustment/logit_adjust.py
RHYTHM = {"sph": ["C", "D"], "chapman": ["AFIB"]}


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def logit_adjust(val_logits, val_y, test_logits, counts, k):
    """Validation-tuned logit adjustment (Menon et al.): subtract tau * log prior, tau chosen on
    validation macro-F1 from LA_GRID, ties to the smaller tau. Returns adjusted test logits, tau."""
    log_pi = np.log(np.maximum(counts / counts.sum(), 1e-12))
    best_tau, best = 0.0, -1.0
    for tau in LA_GRID:
        s = U.macro_f1(val_y, (val_logits - tau * log_pi).argmax(1), k)
        if s > best:
            best_tau, best = float(tau), s
    return test_logits - best_tau * log_pi, best_tau


def ovr_auc_ap(y, logits, k):
    """Per-class one-vs-rest ROC AUC and average precision (AUPRC) from softmax scores;
    NaN for a class absent from y."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    p = softmax(logits)
    auc, ap = np.full(k, np.nan), np.full(k, np.nan)
    for c in range(k):
        t = (y == c).astype(int)
        if 0 < t.sum() < len(t):
            auc[c] = roc_auc_score(t, p[:, c])
            ap[c] = average_precision_score(t, p[:, c])
    return auc, ap


def run_logits(path_dir, seed):
    """Logits of a finished run in an arbitrary run folder (<dir>/seed<n>/logits_*.npz)."""
    d = os.path.join(path_dir, f"seed{seed}")
    done = []
    for f in sorted(glob.glob(os.path.join(d, "results_*.txt"))):
        with open(f, encoding="utf-8", errors="ignore") as fh:
            if "Averaged Results" in fh.read():
                done.append(f)
    if not done:
        return None
    stamp = os.path.basename(done[-1])[-19:-4]
    hits = glob.glob(os.path.join(d, f"logits_*_{stamp}_seed{seed}.npz"))
    if not hits:
        return None
    with np.load(hits[0]) as z:
        return {k: z[k] for k in z.files}


def grid_logits(ds, tag, seed):
    run = U.find_run(ds, tag, seed)
    return None if run is None or run["logits"] is None else U.load_logits(run)


def stage1_logits(ds, tag, seed):
    f = os.path.join(STAGE1_LOGITS, f"{ds}_{tag}_seed{seed}.npz")
    if not os.path.exists(f):
        return None
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def summarise(z, counts, ds, k, la=False):
    """Test metrics of one logits dict: macro-F1 (all, supported), macro AUC / AP over supported
    classes, rhythm-class F1 / AUC / AP. With la=True the logits are logit-adjusted first."""
    names = U.class_names(ds)
    sup = U.supported_classes(ds)
    tl = z["test_logits"]
    tau = np.nan
    if la:
        tl, tau = logit_adjust(z["val_logits"], z["val_y"], tl, counts, k)
    y = z["test_y"]
    pred = tl.argmax(1)
    f = U.per_class_prf(y, pred, k)[2]
    auc, ap = ovr_auc_ap(y, tl, k)
    out = {"f1": f.mean(), "f1_sup": f[sup].mean(), "auc_sup": np.nanmean(auc[sup]),
           "ap_sup": np.nanmean(ap[sup]), "tau": tau}
    for c in RHYTHM[ds]:
        i = names.index(c)
        out[f"f1_{c}"], out[f"auc_{c}"], out[f"ap_{c}"] = f[i], auc[i], ap[i]
    return out
