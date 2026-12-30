"""R1. Interpolation against duplication at equal settings, end-to-end.

Each grid arm (alpha = 1, interpolation) is paired within seed with its rerun at
--smote_alpha 0.001 (duplication: every synthetic sample a copy of one real parent), same
settings file, same flags. Primary metric: supported-class macro-F1, interpolation - duplication.
Pooled estimate: the mean of the per-comparison means, SE = sqrt(sum SE_i^2) / n_comparisons,
95% interval with a t quantile on 4 * n_comparisons degrees of freedom. Equivalence margin +-0.02.
Also: duplication - CE at the same settings (the T3 reference runs), and a check of
the lambda draws in the duplication runs' synthesis logs.

  python analysis/paper/r1_synthesis_vs_duplication.py
Writes out/r1_synthesis_vs_duplication.{csv,txt}.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

import paper_utils as S
from paper_utils import U

ONLINE = "-a1-k5-cap4-pc1_none"
# (dataset, settings key, grid tag of the interpolation arm, T3 cross-entropy reference or None)
# SPH online-sequence is R8 (analysis/paper/r8_queue.py); its settings file is
# shared with no other arm, so there is no cross-entropy run at equal settings for it.
COMPARISONS = [
    ("sph", "offline-raw", "offline-raw-q0.50_none", "ce@L1-interp+otf-L4"),
    ("sph", "online-segment", "online-segment-q0.50" + ONLINE, "ce@otf-L2"),
    ("sph", "online-sequence", "online-sequence-q0.50" + ONLINE, None),
    ("sph", "online-penultimate", "online-penultimate-q0.50" + ONLINE, "ce@L1-interp+otf-L4"),
    ("chapman", "offline-raw", "offline-raw-q0.50_none", "ce@L1-interp"),
    ("chapman", "online-segment", "online-segment-q0.50" + ONLINE, "ce@otf-L2+L3"),
    ("chapman", "online-sequence", "online-sequence-q0.50" + ONLINE, "ce@otf-L2+L3"),
    ("chapman", "online-penultimate", "online-penultimate-q0.50" + ONLINE, "ce@otf-L4"),
]
MARGIN = 0.02


def lam_check(ds, key):
    """Share of the duplication runs' lambdas within 1e-3 of 0 or 1, and the number of rows."""
    lams = []
    for f in glob.glob(os.path.join(S.PAPER_RUNS, ds, f"dup@{key}", "seed*", "synth_*.npz")):
        with np.load(f) as z:
            lams.append(z["lam"].astype(float))
    if not lams:
        return np.nan, 0
    lam = np.concatenate(lams)
    return float(np.mean((lam < 1e-3) | (lam > 1 - 1e-3))), len(lam)


def main():
    os.makedirs(S.OUT, exist_ok=True)
    rows = []
    for ds, key, tag, ce in COMPARISONS:
        k = U.load_cache(ds)["num_classes"]
        for seed in U.SEEDS:
            cnt = S.grid_logits(ds, "none_none", seed)["natural_train_counts"].astype(float)
            srcs = {"interpolation": S.grid_logits(ds, tag, seed),
                    "duplication": S.run_logits(os.path.join(S.PAPER_RUNS, ds, f"dup@{key}"), seed)}
            if ce is not None:
                srcs["cross-entropy"] = S.run_logits(os.path.join(S.MECH_RUNS, ds, ce), seed)
            for model, z in srcs.items():
                if z is None:
                    print("missing", ds, key, model, seed)
                    continue
                rows.append(dict(dataset=ds, settings=key, model=model, seed=seed,
                                 **S.summarise(z, cnt, ds, k)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(S.OUT, "r1_synthesis_vs_duplication.csv"), index=False)

    lines = ["R1. Interpolation (grid, alpha = 1) against duplication (alpha = 0.001) at equal "
             "settings; paired within seed, 95% t-interval over 5 seeds. f1_sup is primary."]
    per = []
    for ds, key, _, _ in COMPARISONS:
        x = df[(df.dataset == ds) & (df.settings == key)].set_index(["model", "seed"])
        if "duplication" not in x.index.get_level_values(0) or len(x.loc["duplication"]) < 5:
            lines.append(f"\n{ds} {key}: duplication runs incomplete")
            continue
        rc = S.RHYTHM[ds]
        mets = ["f1_sup", "f1", "auc_sup", "ap_sup"] + [f"{p}_{c}" for c in rc for p in ("f1", "ap")]
        means = x.groupby(level=0)[mets].mean().round(3)
        frac, n = lam_check(ds, key)
        lines.append(f"\n{ds} {key}  (duplication lambdas within 1e-3 of 0 or 1: "
                     f"{frac:.4f} of {n})")
        lines.append("  means: " + means.to_string().replace("\n", "\n         "))
        for a, b in (("interpolation", "duplication"), ("duplication", "cross-entropy"),
                     ("interpolation", "cross-entropy")):
            if b not in x.index.get_level_values(0):
                continue
            parts = []
            for m in mets:
                mm, h, d = U.paired(x.loc[a][m].values, x.loc[b][m].values)
                parts.append(f"{m} {mm:+.3f}±{h:.3f}")
                if a == "interpolation" and b == "duplication" and m == "f1_sup":
                    per.append(dict(dataset=ds, settings=key, mean=mm, half=h,
                                    se=float(np.std(d, ddof=1) / np.sqrt(len(d))),
                                    excl_zero=abs(mm) > h))
            lines.append(f"  {a} - {b}: " + " | ".join(parts))

    if per:
        p = pd.DataFrame(per)
        n = len(p)
        pooled = p["mean"].mean()
        se = float(np.sqrt((p["se"] ** 2).sum()) / n)
        tq = stats.t.ppf(0.975, 4 * n)
        lo, hi = pooled - tq * se, pooled + tq * se
        lines.append(f"\nPooled interpolation - duplication, supported macro-F1, over {n} comparisons: "
                     f"{pooled:+.4f} [{lo:+.4f}, {hi:+.4f}] (t quantile {tq:.3f}, df {4 * n})")
        favour = p[(p.excl_zero) & (p["mean"] > 0)]
        against = p[(p.excl_zero) & (p["mean"] < 0)]
        lines.append(f"Comparisons whose interval excludes zero: {int(p.excl_zero.sum())} "
                     f"({len(favour)} favour interpolation, {len(against)} favour duplication)")
        online_only = p[p.settings.str.startswith("online")]
        l1 = p[p.settings == "offline-raw"]
        # The decision rule, fixed before the runs.
        if n < len(COMPARISONS):
            rule = "INCOMPLETE: not all comparisons finished"
        elif lo >= -MARGIN and hi <= MARGIN and p.excl_zero.sum() == 0:
            rule = ("Row 1: pooled interval inside +-0.02, no comparison excludes zero -> "
                    "interpolation is interchangeable with duplication")
        elif pooled >= MARGIN and lo > 0:
            pos_l1 = bool(((l1["mean"] > 0) & l1.excl_zero).any())
            rule = ("Row 4: pooled >= +0.02 including L1 -> synthesis adds end-to-end" if pos_l1 else
                    "Row 3: pooled >= +0.02, gain only on-the-fly -> synthesis adds only when the "
                    "encoder trains through it")
        elif pooled <= -MARGIN and hi < 0:
            rule = "Row 5: duplication better than interpolation"
        elif lo <= 0 <= hi:
            rule = ("Row 2: pooled interval includes zero but extends beyond +-0.02 -> no evidence "
                    f"synthesis adds; effects up to {max(abs(lo), abs(hi)):.3f} not excluded")
        else:
            rule = ("Not covered by a row: pooled interval excludes zero but |pooled| < 0.02 -> "
                    "report as a small effect inside the equivalence margin")
        if len(favour) >= 2 and not rule.startswith(("Row 3", "Row 4")):
            rule += ("; NOTE: two or more comparisons exclude zero in favour of interpolation, "
                     "which would weaken the equivalence reading")
        lines.append("Decision rule: " + rule)
        lines.append("On-the-fly comparisons only: mean "
                     f"{online_only['mean'].mean():+.4f}; L1 only: {l1['mean'].mean():+.4f}")
    txt = "\n".join(lines)
    with open(os.path.join(S.OUT, "r1_synthesis_vs_duplication.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
