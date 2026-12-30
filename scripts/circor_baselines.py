"""Per-class test results of the local CirCor baselines, mean +/- sd over seeds 0-4.

  python scripts/circor_baselines.py --dir results/circor/baselines --cache results/circor/circor_all.pkl
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support, roc_auc_score

sys.path.insert(0, ".")
sys.path.insert(0, "analysis/posthoc_adjustment")
import tau_norm  # noqa: E402
from analysis.model_utils import load_model  # noqa: E402
from data.utils.pcg_dataset import records_for_seed  # noqa: E402

ARMS = {"none_none": "Cross-entropy", "none_weighted": "Weighted CE", "none_focal": "Focal",
        "none_class_balanced": "Class-balanced", "none_logit_adjusted": "Logit-adjusted loss"}


def scores(y, logits):
    pred = logits.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    return {"macro_f1": f.mean(), "auc": roc_auc_score(y, prob[:, 1]), "bal_acc": balanced_accuracy_score(y, pred),
            "absent_p": p[0], "absent_r": r[0], "absent_f1": f[0],
            "present_p": p[1], "present_r": r[1], "present_f1": f[1]}


def logits_of(seed_dir):
    return np.load(glob.glob(os.path.join(seed_dir, "logits_*.npz"))[0])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir", required=True)
    a.add_argument("--cache", required=True)
    args = a.parse_args()
    rows = []
    for arm, name in ARMS.items():
        for sd in sorted(glob.glob(os.path.join(args.dir, arm, "seed*"))):
            z = logits_of(sd)
            rows.append({"method": name, "seed": int(sd[-1]), **scores(z["test_y"], z["test_logits"])})

    ce = os.path.join(args.dir, "none_none")
    la = pd.read_csv(os.path.join(ce, "logit_adjust.csv")).set_index("seed")
    tn = pd.read_csv(os.path.join(ce, "tau_norm.csv")).set_index("seed")
    with open(args.cache, "rb") as f:
        cache = pickle.load(f)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for sd in sorted(glob.glob(os.path.join(ce, "seed*"))):
        s = int(sd[-1])
        z = logits_of(sd)
        c = z["natural_train_counts"]
        adj = z["test_logits"] - la.loc[s, "tau"] * np.log(c / c.sum())
        rows.append({"method": f"CE + post-hoc LA", "seed": s, "tau": la.loc[s, "tau"], **scores(z["test_y"], adj)})
        model, _ = load_model(glob.glob(os.path.join(sd, "best_model_*.pt"))[0], device)
        w = model.classifier.weight.detach().cpu().numpy().astype(np.float64)
        recs = records_for_seed(cache, s)
        h = tau_norm.penultimate(model, [recs[i] for i in z["test_idx"]], device)
        rows.append({"method": "CE + tau-norm", "seed": s, "tau": tn.loc[s, "tau"],
                     **scores(z["test_y"], tau_norm.tau_logits(h, w, tn.loc[s, "tau"]))})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.dir, "per_seed.csv"), index=False)
    cols = ["present_p", "present_r", "present_f1", "absent_p", "absent_r", "absent_f1", "macro_f1", "auc", "bal_acc"]
    order = list(dict.fromkeys(df["method"]))
    g = df.groupby("method", sort=False)[cols]
    table = g.mean().map(lambda v: f"{v:.3f}") + " +/- " + g.std().fillna(0).map(lambda v: f"{v:.3f}")
    table.insert(0, "seeds", g.size())
    table = table.loc[order]
    table.to_csv(os.path.join(args.dir, "summary.csv"))
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table)
        if "tau" in df:
            print("\npost-hoc tau per seed:")
            print(df.dropna(subset=["tau"]).pivot(index="seed", columns="method", values="tau"))


if __name__ == "__main__":
    main()
