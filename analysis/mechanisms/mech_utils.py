"""Shared helpers for the mechanism analyses (analysis/mechanisms/).

Read-only with respect to everything outside analysis/mechanisms/: these helpers load finished
runs from results/grid/ and never write there.

Run from the repo root:  python analysis/mechanisms/<script>.py
"""
import glob
import json
import os
import pickle
import re
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

ROOT = os.path.join(REPO, "results", "grid")
OUT = os.path.join(REPO, "analysis", "mechanisms", "out")
FIG = os.path.join(REPO, "analysis", "mechanisms", "figures")
DATASETS = ("sph", "chapman")
SEEDS = (0, 1, 2, 3, 4)
QS = ("0.70", "0.50", "0.35")
ONLINE = "-a1-k5-cap4-pc1"
SEED = 1234            # RNG seed for every analysis-side random draw
T975_DF4 = 2.776       # t quantile for a 95% interval over 5 seeds
MIN_TEST_N = 10        # classes with fewer test records are reported but not interpreted

DEPTH_OF = {"raw": "L1", "segment": "L2", "sequence": "L3", "penultimate": "L4"}
LATENT_DEPTHS = ("segment", "sequence", "penultimate")


def arm_tag(kind, depth=None, q="0.50"):
    """results/grid/<dataset>/<tag>/ for one arm."""
    if kind == "offline":
        return f"offline-{depth}-q{q}_none"
    if kind == "online":
        return f"online-{depth}-q{q}{ONLINE}_none"
    if kind == "random":
        return f"random-{depth}-q{q}_none"
    if kind == "cbs":
        return f"none-cbs-q{q}_none"
    if kind == "crt":
        return "crt-penultimate_none"
    return f"none_{kind}"          # none, weighted, focal, class_balanced


def hparams_key(tag):
    """The hparams/<dataset>/<key>.json an arm tag was run with."""
    if tag.startswith("none-cbs"):
        return "cbs"
    if tag.startswith("crt"):
        return "crt"
    if tag.startswith("none_"):
        return tag
    m = re.match(r"(offline|online|random)-(raw|segment|sequence|penultimate)", tag)
    return f"{m.group(1)}-{m.group(2)}"


def load_hparams(dataset, tag):
    with open(os.path.join(ROOT, "hparams", dataset, hparams_key(tag) + ".json")) as f:
        return json.load(f)


def all_tags(dataset):
    d = os.path.join(ROOT, dataset)
    return sorted(t for t in os.listdir(d)
                  if os.path.isdir(os.path.join(d, t)) and t != "tuneseed-bank")


def find_run(dataset, tag, seed):
    """Files of the finished run of one arm and seed, or None.

    A seed folder can hold more than one attempt (a crashed run leaves a results file with no
    'Averaged Results'). The finished attempt is the one whose results file has that line; its
    logits, synthesis log and model share its timestamp.
    """
    d = os.path.join(ROOT, dataset, tag, f"seed{seed}")
    done = []
    for f in sorted(glob.glob(os.path.join(d, "results_*.txt"))):
        with open(f, encoding="utf-8", errors="ignore") as fh:
            if "Averaged Results" in fh.read():
                done.append(f)
    if not done:
        return None
    res = done[-1]
    stamp = re.search(r"_(\d{8}_\d{6})\.txt$", res).group(1)

    def one(pattern):
        hits = glob.glob(os.path.join(d, pattern))
        return hits[0] if hits else None

    run = {"dir": d, "results": res, "stamp": stamp, "n_attempts": len(glob.glob(os.path.join(d, "results_*.txt"))),
           "logits": one(f"logits_*_{stamp}_seed{seed}.npz"),
           "synth": one(f"synth_*_{stamp}_seed{seed}.npz"),
           "model": one(f"best_model_*_{stamp}_seed{seed}.pt"),
           "snapshots": sorted(glob.glob(os.path.join(d, "snapshots", f"model_*_{stamp}_seed{seed}_epoch*.pt")),
                               key=lambda p: int(re.search(r"epoch(\d+)", p).group(1)))}
    s1 = glob.glob(os.path.join(ROOT, dataset, tag, "stage1", f"stage1_*_seed{seed}.pt"))
    run["stage1"] = s1[0] if len(s1) == 1 else (s1 or None)
    return run


def load_logits(run):
    with np.load(run["logits"]) as z:
        return {k: z[k] for k in z.files}


_CACHE = {}


def load_cache(dataset):
    """The preprocessed dataset the runs trained on: records [(beats, rr, label)], class names."""
    if dataset not in _CACHE:
        with open(os.path.join(ROOT, "cache", f"{dataset}.pkl"), "rb") as f:
            _CACHE[dataset] = pickle.load(f)
    return _CACHE[dataset]


def class_names(dataset):
    m = load_cache(dataset)["class_mapping"]
    inv = {v: k for k, v in m.items()}
    return [str(inv[i]) for i in range(len(inv))]


def load_split(dataset, seed):
    with np.load(os.path.join(REPO, "splits", f"{dataset}_seed{seed}.npz")) as z:
        return z["train_idx"], z["val_idx"], z["test_idx"]


# --- metrics ---------------------------------------------------------------------------

def per_class_prf(y, pred, num_classes):
    """Per-class precision, recall, F1 and support (zero where undefined, as in train.py)."""
    p = np.zeros(num_classes)
    r = np.zeros(num_classes)
    f = np.zeros(num_classes)
    n = np.bincount(y, minlength=num_classes)
    for c in range(num_classes):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        p[c] = tp / (tp + fp) if tp + fp else 0.0
        r[c] = tp / (tp + fn) if tp + fn else 0.0
        f[c] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return p, r, f, n


def macro_f1(y, pred, num_classes, classes=None):
    f = per_class_prf(y, pred, num_classes)[2]
    return float(f.mean() if classes is None else f[list(classes)].mean())


def supported_classes(dataset, min_n=MIN_TEST_N):
    """Classes with at least `min_n` test records in every evaluation seed."""
    y = np.array([r[2] for r in load_cache(dataset)["records"]])
    k = load_cache(dataset)["num_classes"]
    counts = np.stack([np.bincount(y[load_split(dataset, s)[2]], minlength=k) for s in SEEDS])
    return [c for c in range(k) if counts[:, c].min() >= min_n]


# --- statistics --------------------------------------------------------------------------

def mean_ci(x):
    """Mean and 95% t-interval half-width over seeds (n = 5 -> 2.776 * SE)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return float(x.mean()), float("nan")
    from scipy import stats
    t = stats.t.ppf(0.975, n - 1)
    return float(x.mean()), float(t * x.std(ddof=1) / np.sqrt(n))


def paired(a, b):
    """Paired difference a - b across seeds: mean, 95% half-width, and the per-seed values."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    m, h = mean_ci(d)
    return m, h, d


def fmt_ci(m, h, digits=3):
    return f"{m:+.{digits}f} [{m - h:+.{digits}f}, {m + h:+.{digits}f}]"
