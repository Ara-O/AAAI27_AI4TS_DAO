"""Post-hoc logit adjustment (Menon et al., 2021) of trained models, with tau tuned on validation.

Each seed's saved logits are shifted by -tau * log(pi), where pi is the class distribution of
that seed's natural training fold, and tau is picked on validation macro-F1 from 0 to 3 in
steps of 0.25. No model is loaded: everything comes from the logits_*.npz files that
--save_logits writes.

  python analysis/posthoc_adjustment/logit_adjust.py --run_dir results/grid/sph/none_none
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from posthoc_common import evaluate_logits, fast_macro_f1

TAU_GRID = np.arange(0.0, 3.0001, 0.25)


def one_seed(path):
    z = np.load(path)
    counts = z["natural_train_counts"]
    log_pi = np.log(np.maximum(counts / counts.sum(), 1e-12))
    k = len(counts)
    best_tau, best = 0.0, -1.0
    for tau in TAU_GRID:   # strict improvement only, so a tie keeps the smaller tau
        score = fast_macro_f1(z["val_y"], (z["val_logits"] - tau * log_pi).argmax(1), k)
        if score > best:
            best_tau, best = float(tau), score
    raw = evaluate_logits(z["test_logits"], z["test_y"], k)
    adj = evaluate_logits(z["test_logits"] - best_tau * log_pi, z["test_y"], k)
    return {"tau": best_tau, "val_macro_f1": best,
            **{f"raw_{m}": raw[m] for m in ("macro_f1", "macro_auc_ovr", "accuracy")},
            **{m: adj[m] for m in ("macro_f1", "macro_auc_ovr", "accuracy",
                                   "macro_precision", "macro_recall")}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True, help="Arm folder holding seed*/ subfolders")
    args = p.parse_args()

    rows = []
    for seed_dir in sorted(glob.glob(os.path.join(args.run_dir, "seed*"))):
        files = glob.glob(os.path.join(seed_dir, "logits_*.npz"))
        if not files:
            print(f"{seed_dir}: no logits, skipped")
            continue
        r = one_seed(files[0])
        rows.append({"seed": os.path.basename(seed_dir)[4:], **r})
        print(f"{seed_dir}: tau {r['tau']:.2f} | macro-F1 {r['raw_macro_f1']:.3f} -> "
              f"{r['macro_f1']:.3f} | AUC {r['raw_macro_auc_ovr']:.3f} -> {r['macro_auc_ovr']:.3f}")
    if not rows:
        raise SystemExit(f"no logits under {args.run_dir}")

    out = os.path.join(args.run_dir, "logit_adjust.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for m in ("macro_f1", "macro_auc_ovr", "accuracy"):
        raw, adj = (np.array([r[k] for r in rows]) for k in (f"raw_{m}", m))
        print(f"{m:14s} raw {raw.mean():.3f}±{raw.std():.3f} -> adjusted {adj.mean():.3f}±{adj.std():.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
