"""X3 (no training): what does rebalancing add at equal settings? SPH only.

T3 showed that a method beats cross-entropy trained with the same settings, mostly in class D.
Two checks on the models involved:

a. L3 read-out (ridge R^2, as in P1) of mean RR and of RR variability (std / mean) in the
   cross-entropy models trained with each method's settings and with rescaled RR (runs/, from
   run_training.py), against the method arms that kept a model (out/p1_probes.csv).
b. Ranking against threshold: per-class AUC for C and D, and test F1 after per-class logit
   offsets tuned on validation macro-F1, for cross-entropy and method at equal settings.

Writes out/x3_rr_after_rebalancing.csv (a) and out/x3_threshold_check.csv (b).

  python analysis/mechanisms/x3_rr_after_rebalancing.py
"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import mech_utils as U
import levels as L
from run_training import RUNS
from t3_settings_vs_method import new_run, probe_rr, table

DS = "sph"
# new run -> RR scale it was trained with
NEW = {"ce@otf-L2": 1, "ce@L1-interp+otf-L4": 1, "ce@cbs": 1, "cbs@ce": 1,
       "ce@ce-arm-rr-x30": 30, "ce@L3-arm-rr-x30": 30}
# grid arms with a saved model: label -> (kind, arm depth in p1_probes.csv, tag)
GRID = {"on-the-fly L2 (grid)": ("on-the-fly final", "L2", U.arm_tag("online", "segment")),
        "on-the-fly L4 (grid)": ("on-the-fly final", "L4", U.arm_tag("online", "penultimate")),
        "CE arm (grid)": ("CE arm", "-", "none_none")}
# (b) run name or tag, is it a new run
THRESHOLD = [("ce@otf-L2", True), (U.arm_tag("online", "segment"), False),
             ("ce@L1-interp+otf-L4", True), (U.arm_tag("online", "penultimate"), False),
             (U.arm_tag("offline", "raw"), False),
             ("ce@cbs", True), (U.arm_tag("cbs"), False),
             ("none_none", False), ("cbs@ce", True), ("ce@ce-arm-rr-x30", True)]


def adjusted_f1(z, k):
    """Per-class test F1 after additive logit offsets chosen on validation macro-F1."""
    b, grid = np.zeros(k), np.linspace(-3, 3, 25)
    for _ in range(2):
        for c in range(k):
            best = (-1.0, 0.0)
            for g in grid:
                bb = b.copy()
                bb[c] = g
                f = U.macro_f1(z["val_y"], (z["val_logits"] + bb).argmax(1), k)
                if f > best[0]:
                    best = (f, g)
            b[c] = best[1]
    return U.per_class_prf(z["test_y"], (z["test_logits"] + b).argmax(1), k)[2]


def main():
    pd.set_option("display.width", 220)
    names, sup = U.class_names(DS), U.supported_classes(DS)
    k, c_, d_ = len(names), names.index("C"), names.index("D")

    # ---- (a)
    device = L.gpu(cap_gb=20)
    p1 = pd.read_csv(os.path.join(U.OUT, "p1_probes.csv"))
    p1 = p1[(p1.dataset == DS) & (p1.level == "L3")]
    rows = []
    for name, scale in NEW.items():
        f1 = table(DS, name, new=True)
        for seed in U.SEEDS:
            path = glob.glob(os.path.join(RUNS, DS, name, f"seed{seed}", "best_model_*.pt"))[0]
            mean, cv = probe_rr(DS, seed, path, scale, device, both=True)
            rows.append(dict(run=name, seed=seed, r2_rr_mean=mean, r2_rr_cv=cv,
                             f1_C=f1.f1_C[seed], f1_D=f1.f1_D[seed], f1_sup=f1.f1_sup[seed]))
    for label, (kind, depth, tag) in GRID.items():
        g = p1[(p1.kind == kind) & (p1.arm_depth == depth)].sort_values("seed")
        f1 = table(DS, tag, new=False)
        for seed, mean, cv in zip(g.seed, g.r2_rr_mean, g.r2_rr_cv):
            rows.append(dict(run=label, seed=seed, r2_rr_mean=mean, r2_rr_cv=cv,
                             f1_C=f1.f1_C[seed], f1_D=f1.f1_D[seed], f1_sup=f1.f1_sup[seed]))
    a = pd.DataFrame(rows)
    a.to_csv(os.path.join(U.OUT, "x3_rr_after_rebalancing.csv"), index=False)
    print("X3a (SPH). L3 read-out R^2 of mean RR and of RR variability: median over 5 seeds "
          "[min, max for the mean]; F1: mean over seeds")
    s = a.groupby("run", sort=False).agg(
        r2_mean=("r2_rr_mean", "median"), r2_mean_min=("r2_rr_mean", "min"),
        r2_mean_max=("r2_rr_mean", "max"), r2_cv=("r2_rr_cv", "median"),
        r2_cv_min=("r2_rr_cv", "min"), r2_cv_max=("r2_rr_cv", "max"),
        f1_C=("f1_C", "mean"), f1_D=("f1_D", "mean"), f1_sup=("f1_sup", "mean"))
    print(s.round(3).to_string())
    for col in ("r2_rr_mean", "r2_rr_cv"):
        rho = a[[col, "f1_D"]].corr(method="spearman").iloc[0, 1]
        print(f"Spearman over all {len(a)} models, {col} against class-D F1: {rho:.2f}")

    # ---- (b)
    rows = []
    for name, new in THRESHOLD:
        for seed in U.SEEDS:
            z = new_run(DS, name, seed) if new else U.load_logits(U.find_run(DS, name, seed))
            y, lg = z["test_y"], z["test_logits"]
            f = U.per_class_prf(y, lg.argmax(1), k)[2]
            logp = lg - np.logaddexp.reduce(lg, 1, keepdims=True)
            fa = adjusted_f1(z, k)
            rows.append(dict(run=name, seed=seed, f1=f.mean(), f1_sup=f[sup].mean(), f1_D=f[d_],
                             auc_C=roc_auc_score(y == c_, logp[:, c_]),
                             auc_D=roc_auc_score(y == d_, logp[:, d_]),
                             adj_f1=fa.mean(), adj_f1_sup=fa[sup].mean(), adj_f1_D=fa[d_]))
    b = pd.DataFrame(rows)
    b.to_csv(os.path.join(U.OUT, "x3_threshold_check.csv"), index=False)
    print("\nX3b (SPH). Mean over 5 seeds; adj_ = after validation-tuned per-class logit offsets")
    print(b.groupby("run", sort=False).mean(numeric_only=True).drop(columns="seed").round(3).to_string())


if __name__ == "__main__":
    main()
