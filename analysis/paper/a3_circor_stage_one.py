"""A3: CirCor two-stage arms against their own stage-one models.

For each two-stage arm at q = 0.50 (state, beat, recording, penultimate), the banked stage-one
model was scored on test by run_queue.py (train.py with --stage1_ckpt and --resample none, no
gradient step; analysis/paper/runs/circor/stage1@offline-<depth>/). This compares it with the
arm's final, retrained model (results/circor/circor/offline-<depth>-q0.50_none/), and
with the stage-one model after validation-tuned logit adjustment, on Present F1, macro-F1, AUC and
average precision of Present.

  python analysis/paper/a3_circor_stage_one.py
Writes out/a3_circor_stage_one.{csv,txt}.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import paper_utils as S
from paper_utils import U

GRID = os.path.join(S.REPO, "results", "circor", "circor")
DEPTHS = ("state", "beat", "recording", "penultimate")
PRESENT = 1      # class order Absent, Present (per-class tables of the CirCor grid's results files)


def scores(y, logits):
    pred = logits.argmax(1)
    p, r, f, _ = U.per_class_prf(y, pred, 2)
    prob = S.softmax(logits)[:, PRESENT]
    return dict(present_f1=f[PRESENT], macro_f1=f.mean(), auc=roc_auc_score(y == PRESENT, prob),
                ap=average_precision_score(y == PRESENT, prob))


def main():
    os.makedirs(S.OUT, exist_ok=True)
    rows = []
    for depth in DEPTHS:
        for seed in U.SEEDS:
            s1 = S.run_logits(os.path.join(S.PAPER_RUNS, "circor", f"stage1@offline-{depth}"), seed)
            fin = S.run_logits(os.path.join(GRID, f"offline-{depth}-q0.50_none"), seed)
            if s1 is None or fin is None:
                print("missing", depth, seed)
                continue
            assert np.array_equal(s1["test_y"], fin["test_y"]), "test sets differ"
            cnt = fin["natural_train_counts"].astype(float)
            la, tau = S.logit_adjust(s1["val_logits"], s1["val_y"], s1["test_logits"], cnt, 2)
            for model, logits in (("stage one", s1["test_logits"]), ("stage one + LA", la),
                                  ("retrained", fin["test_logits"])):
                rows.append(dict(depth=depth, seed=seed, model=model,
                                 tau=tau if model == "stage one + LA" else np.nan,
                                 **scores(fin["test_y"], logits)))
    df = pd.DataFrame(rows)
    if df.empty:
        print("no finished stage-one evaluations yet")
        return
    df.to_csv(os.path.join(S.OUT, "a3_circor_stage_one.csv"), index=False)

    mets = ["present_f1", "macro_f1", "auc", "ap"]
    lines = ["A3. CirCor, retrained two-stage model against its own stage-one model (q = 0.50); "
             "paired within seed, 95% half-width."]
    confirmed, broken = [], []
    for depth in DEPTHS:
        x = df[df.depth == depth].set_index(["model", "seed"]).sort_index()
        if x.empty or len(x.loc["stage one"]) < 5:
            lines.append(f"\n{depth}: incomplete")
            continue
        lines.append(f"\n{depth}: means\n  " +
                     x.groupby(level=0)[mets].mean().round(3).to_string().replace("\n", "\n  "))
        for a, b in (("retrained", "stage one"), ("retrained", "stage one + LA")):
            parts = []
            for m in mets:
                mm, h, _ = U.paired(x.loc[a][m].values, x.loc[b][m].values)
                parts.append(f"{m} {mm:+.3f}±{h:.3f}")
            lines.append(f"  {a} - {b}: " + " | ".join(parts))
        d, h, _ = U.paired(x.loc["retrained"]["present_f1"].values, x.loc["stage one"]["present_f1"].values)
        da, ha, _ = U.paired(x.loc["retrained"]["auc"].values, x.loc["stage one"]["auc"].values)
        if abs(d) <= 0.02 and not (da - ha > 0):
            confirmed.append(depth)
        if abs(d) > 0.03 and abs(d) > h:
            broken.append(depth)
    if len(confirmed) == len(DEPTHS):
        rule = "confirmed at every depth (|delta Present F1| <= 0.02, no AUC gain) -> two-stage = stage one holds on CirCor"
    elif broken:
        rule = f"|delta| > 0.03 with interval excluding zero at {', '.join(broken)} -> two-stage differs from stage one on CirCor"
    else:
        rule = (f"confirmed at {', '.join(confirmed) or 'no depth'}; the rest fall between the written rows "
                "-> report per depth")
    lines.append("\nDecision rule: " + rule)
    txt = "\n".join(lines)
    with open(os.path.join(S.OUT, "a3_circor_stage_one.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
