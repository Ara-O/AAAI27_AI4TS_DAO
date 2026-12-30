"""Per-class test results of the local CirCor grid, mean +/- sd over seeds 0-4, every arm.

  python scripts/circor_summary.py
Writes results/circor/per_seed.csv and results/circor/summary.csv. A seed whose validation macro-F1 is at the
majority-class floor (<= 0.50) is flagged as collapsed.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from circor_baselines import scores  # noqa: E402

G = sys.argv[1] if len(sys.argv) > 1 else "results/circor"


def arm_name(tag):
    tag = tag.replace("-a1-k5-cap4-pc1", "").replace("_none", "")
    return {"none": "CE", "none-cbs-q0.50": "CBS", "crt-penultimate": "cRT"}.get(tag, tag)


def main():
    rows = []
    for d in sorted(glob.glob(f"{G}/circor/*")):
        tag = os.path.basename(d)
        if tag == "tuneseed-bank":
            continue
        for sd in sorted(glob.glob(f"{d}/seed*")):
            f = glob.glob(f"{sd}/logits_*.npz")
            if not f:
                rows.append({"arm": arm_name(tag), "seed": int(sd[-1]), "missing": True})
                continue
            z = np.load(f[0])
            val = scores(z["val_y"], z["val_logits"])
            rows.append({"arm": arm_name(tag), "seed": int(sd[-1]), "val_macro_f1": val["macro_f1"],
                         **scores(z["test_y"], z["test_logits"])})
        if tag == "none_none":
            # Post-hoc LA per class from the CE logits; tau-norm's macro-F1/AUC from its csv
            la = pd.read_csv(f"{d}/logit_adjust.csv").set_index("seed")
            for sd in sorted(glob.glob(f"{d}/seed*")):
                s, z = int(sd[-1]), np.load(glob.glob(f"{sd}/logits_*.npz")[0])
                c = z["natural_train_counts"]
                adj = z["test_logits"] - la.loc[s, "tau"] * np.log(c / c.sum())
                rows.append({"arm": "CE + post-hoc LA", "seed": s, "tau": la.loc[s, "tau"],
                             "val_macro_f1": la.loc[s, "val_macro_f1"], **scores(z["test_y"], adj)})
            tn = pd.read_csv(f"{d}/tau_norm.csv")
            rows.extend({"arm": "CE + tau-norm", "seed": r["seed"], "tau": r["tau"],
                         "val_macro_f1": r["val_macro_f1"], "macro_f1": r["macro_f1"],
                         "auc": r["macro_auc_ovr"]} for r in tn.to_dict("records"))
    df = pd.DataFrame(rows)
    df["collapsed"] = df.get("val_macro_f1", pd.Series(dtype=float)) <= 0.50
    df.to_csv(f"{G}/per_seed.csv", index=False)
    cols = [c for c in ["present_p", "present_r", "present_f1", "macro_f1", "auc"] if c in df]
    g = df.groupby("arm", sort=False)
    t = g[cols].mean().map(lambda v: f"{v:.3f}") + "±" + g[cols].std().fillna(0).map(lambda v: f"{v:.3f}")
    t.insert(0, "n", g["present_f1"].count())
    t.insert(1, "collapsed", g["collapsed"].sum())
    t["_k"] = g["present_f1"].mean()
    t = t.sort_values("_k", ascending=False).drop(columns="_k")
    t.to_csv(f"{G}/summary.csv")
    lr = {os.path.basename(h)[:-5]: json.load(open(h))["lr"] for h in glob.glob(f"{G}/hparams/*.json")}
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(t)
        print("\ncollapsed seeds:")
        print(df[df["collapsed"]][["arm", "seed", "val_macro_f1", "present_f1"]].to_string(index=False))
        print("\ntuned lr:", {k: f"{v:.1e}" for k, v in sorted(lr.items())})


if __name__ == "__main__":
    main()
