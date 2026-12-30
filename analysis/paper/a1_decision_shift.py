"""A1. Decision shift or representation change? No training; saved logits only.

Part A, two-stage arms (q = 0.50): is retraining above a frozen level more than a threshold
shift of the stage-one model? Compares the stage-one model, the stage-one model after
validation-tuned logit adjustment (LA), and the retrained model, on macro-F1 and on the
threshold-free macro AUC and macro average precision (AP) over supported classes.

Part B, end-to-end methods against cross-entropy with the same settings (the T3 / X2 runs in
analysis/mechanisms/runs/): is the gain in ranking (AUC, AP) or only in thresholds (F1 after
LA of both)? AP is reported because one-vs-rest ROC AUC is insensitive for 1-2% classes.

  python analysis/paper/a1_decision_shift.py
Writes out/a1_decision_shift.csv (per seed) and out/a1_decision_shift.txt (paired summaries).
"""
import os

import numpy as np
import pandas as pd

import paper_utils as S
from paper_utils import U

PART_A = {"L2": "offline-segment-q0.50_none", "L3": "offline-sequence-q0.50_none",
          "L4": "offline-penultimate-q0.50_none", "L4-cRT": "crt-penultimate_none"}
STAGE1_OF = {"L4-cRT": "offline-penultimate-q0.50_none"}

# (label, reference = cross-entropy with the same settings, method); a source is either
# ("grid", tag) or ("mech", run name under analysis/mechanisms/runs/<ds>/)
PART_B = {
    "sph": [
        ("L1 interp @ L1 settings", ("mech", "ce@L1-interp+otf-L4"), ("grid", "offline-raw-q0.50_none")),
        ("otf-L4 @ its settings", ("mech", "ce@L1-interp+otf-L4"),
         ("grid", "online-penultimate-q0.50-a1-k5-cap4-pc1_none")),
        ("otf-L2 @ its settings", ("mech", "ce@otf-L2"), ("grid", "online-segment-q0.50-a1-k5-cap4-pc1_none")),
        ("CBS @ its settings", ("mech", "ce@cbs"), ("grid", "none-cbs-q0.50_none")),
        ("CBS @ CE-arm settings", ("grid", "none_none"), ("mech", "cbs@ce")),
        ("RR x30 @ CE-arm settings (no rebalancing)", ("grid", "none_none"), ("mech", "ce@ce-arm-rr-x30")),
    ],
    "chapman": [
        ("L1 interp @ L1 settings", ("mech", "ce@L1-interp"), ("grid", "offline-raw-q0.50_none")),
        ("otf-L2 @ its settings", ("mech", "ce@otf-L2+L3"), ("grid", "online-segment-q0.50-a1-k5-cap4-pc1_none")),
        ("otf-L3 @ its settings", ("mech", "ce@otf-L2+L3"), ("grid", "online-sequence-q0.50-a1-k5-cap4-pc1_none")),
        ("otf-L4 @ its settings", ("mech", "ce@otf-L4"), ("grid", "online-penultimate-q0.50-a1-k5-cap4-pc1_none")),
        ("CBS @ its settings", ("mech", "ce@cbs"), ("grid", "none-cbs-q0.50_none")),
        ("CBS @ CE-arm settings", ("grid", "none_none"), ("mech", "cbs@ce")),
    ],
}


def load(ds, src, seed):
    kind, name = src
    if kind == "grid":
        return S.grid_logits(ds, name, seed)
    return S.run_logits(os.path.join(S.MECH_RUNS, ds, name), seed)


def counts_for(ds, seed):
    z = S.grid_logits(ds, "none_none", seed)
    return z["natural_train_counts"].astype(float)


def main():
    os.makedirs(S.OUT, exist_ok=True)
    rows = []
    for ds in U.DATASETS:
        k = U.load_cache(ds)["num_classes"]
        for seed in U.SEEDS:
            cnt = counts_for(ds, seed)
            for depth, tag in PART_A.items():
                s1 = S.stage1_logits(ds, STAGE1_OF.get(depth, tag), seed)
                fin = S.grid_logits(ds, tag, seed)
                for label, z, la in (("stage one", s1, False), ("stage one + LA", s1, True),
                                     ("retrained", fin, False), ("retrained + LA", fin, True)):
                    rows.append(dict(part="A", dataset=ds, comparison=depth, model=label, seed=seed,
                                     **S.summarise(z, cnt, ds, k, la=la)))
            for label, ref, meth in PART_B[ds]:
                zr, zm = load(ds, ref, seed), load(ds, meth, seed)
                if zr is None or zm is None:
                    print("missing", ds, label, seed)
                    continue
                for role, z in (("reference", zr), ("method", zm)):
                    for la in (False, True):
                        rows.append(dict(part="B", dataset=ds, comparison=label,
                                         model=role + (" + LA" if la else ""), seed=seed,
                                         **S.summarise(z, cnt, ds, k, la=la)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(S.OUT, "a1_decision_shift.csv"), index=False)

    lines = []
    metrics_all = ["f1", "f1_sup", "auc_sup", "ap_sup"]
    for ds in U.DATASETS:
        rc = S.RHYTHM[ds]
        mets = metrics_all + [f"{p}_{c}" for c in rc for p in ("f1", "auc", "ap")]
        d = df[df.dataset == ds]
        lines.append(f"\n=== {ds}  Part A: two-stage (q = 0.50). Means over 5 seeds.")
        a = d[d.part == "A"].groupby(["comparison", "model"])[mets].mean().round(3)
        lines.append(a.to_string())
        lines.append(f"\n{ds} Part A: paired differences, 95% half-width over seeds")
        for comp in PART_A:
            x = d[(d.part == "A") & (d.comparison == comp)].set_index(["model", "seed"])
            for a_, b_ in (("retrained", "stage one"), ("retrained", "stage one + LA"),
                           ("retrained + LA", "stage one + LA")):
                parts = []
                for m in mets:
                    mm, h, _ = U.paired(x.loc[a_][m].values, x.loc[b_][m].values)
                    parts.append(f"{m} {mm:+.3f}±{h:.3f}")
                lines.append(f"  {comp:7s} {a_} - {b_}: " + " | ".join(parts))
        lines.append(f"\n=== {ds}  Part B: method minus cross-entropy at the same settings")
        for label, _, _ in PART_B[ds]:
            x = d[(d.part == "B") & (d.comparison == label)].set_index(["model", "seed"])
            if x.empty:
                continue
            for a_, b_ in (("method", "reference"), ("method + LA", "reference + LA")):
                parts = []
                for m in mets:
                    mm, h, _ = U.paired(x.loc[a_][m].values, x.loc[b_][m].values)
                    parts.append(f"{m} {mm:+.3f}±{h:.3f}")
                lines.append(f"  {label}: {a_} - {b_}: " + " | ".join(parts))
            means = x.groupby(level=0)[mets].mean().round(3)
            lines.append("    means: " + means.to_string().replace("\n", "\n           "))
    txt = "\n".join(lines)
    with open(os.path.join(S.OUT, "a1_decision_shift.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
