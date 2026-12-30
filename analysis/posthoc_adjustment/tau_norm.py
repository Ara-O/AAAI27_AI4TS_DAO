"""Post-hoc tau-normalization (Kang et al., 2020) of trained models, with tau tuned on validation.

Each class's classifier weight vector is rescaled to w_c / ||w_c||^tau, so classes whose
weights grew large from seeing more data lose their head start. The bias is dropped, as in
Kang et al. tau = 0 is therefore the unnormalized classifier without its bias, and the
unadjusted model ("raw", bias included) is reported beside it.

Needs runs made with --keep_ckpt and --save_logits (seed folders holding best_model_*.pt and
logits_*.npz). The penultimate features are recomputed from the checkpoint, and the classifier
applied to them must reproduce the saved logits, or the seed is refused.

  python analysis/posthoc_adjustment/tau_norm.py --run_dir results/grid/sph/none_none \
      --data_cache results/grid/cache/sph.pkl

Works on the PCG HAN too: with a CirCor cache, each seed's records come from that seed's
segmentation.
"""
import argparse
import csv
import glob
import os
import pickle
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

from analysis.model_utils import load_model
from data.utils.dataset_class import ECGDataset
from data.utils.pcg_dataset import PCGDataset, records_for_seed
from posthoc_common import evaluate_logits, fast_macro_f1

TAU_GRID = np.round(np.arange(0.0, 2.0001, 0.1), 2)


@torch.no_grad()
def penultimate(model, records, device, batch_size=64):
    """Penultimate features of `records`, in order, batched by beat count."""
    ds = (PCGDataset if hasattr(model, "lstm_state") else ECGDataset)(records)
    by_len = {}
    for i, n in enumerate(ds.num_beats):
        by_len.setdefault(n, []).append(i)
    out = None
    for idxs in by_len.values():
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start:start + batch_size]
            batch = ds.collate([ds[i] for i in chunk])
            h = model.penultimate(batch["beats"].to(device), batch["rr"].to(device)).cpu().numpy()
            if out is None:
                out = np.zeros((len(records), h.shape[1]), dtype=np.float64)
            out[chunk] = h
    return out


def tau_logits(h, w, tau):
    norms = np.linalg.norm(w, axis=1, keepdims=True)
    return h @ (w / norms ** tau).T


def one_seed(seed_dir, records, device):
    ckpt = glob.glob(os.path.join(seed_dir, "best_model_*.pt"))
    logits = glob.glob(os.path.join(seed_dir, "logits_*.npz"))
    if not ckpt or not logits:
        return None
    z = np.load(logits[0])
    model, _ = load_model(ckpt[0], device)
    w = model.classifier.weight.detach().cpu().numpy().astype(np.float64)
    b = model.classifier.bias.detach().cpu().numpy().astype(np.float64)
    k = w.shape[0]

    h = {s: penultimate(model, [records[i] for i in z[f"{s}_idx"]], device) for s in ("val", "test")}
    # Dropout is off in eval, so the classifier is affine in the features.
    gap = max(np.abs(h[s] @ w.T + b - z[f"{s}_logits"]).max() for s in ("val", "test"))
    if gap > 1e-3:
        raise SystemExit(f"{seed_dir}: recomputed logits differ from the saved ones by {gap:.2e}; "
                         "the checkpoint does not match the logits")

    best_tau, best = 0.0, -1.0
    for tau in TAU_GRID:   # strict improvement only, so a tie keeps the smaller tau
        score = fast_macro_f1(z["val_y"], tau_logits(h["val"], w, tau).argmax(1), k)
        if score > best:
            best_tau, best = float(tau), score
    raw = evaluate_logits(z["test_logits"], z["test_y"], k)
    adj = evaluate_logits(tau_logits(h["test"], w, best_tau), z["test_y"], k)
    return {"tau": best_tau, "val_macro_f1": best, "logit_gap": gap,
            **{f"raw_{m}": raw[m] for m in ("macro_f1", "macro_auc_ovr", "accuracy")},
            **{m: adj[m] for m in ("macro_f1", "macro_auc_ovr", "accuracy",
                                   "macro_precision", "macro_recall")}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True, help="Arm folder holding seed*/ subfolders")
    p.add_argument("--data_cache", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    with open(args.data_cache, "rb") as f:
        cache = pickle.load(f)

    rows = []
    for seed_dir in sorted(glob.glob(os.path.join(args.run_dir, "seed*"))):
        # A PCG cache holds one segmentation per seed, so its records differ by seed
        records = (records_for_seed(cache, int(os.path.basename(seed_dir)[4:]))
                   if "audio" in cache else cache["records"])
        r = one_seed(seed_dir, records, args.device)
        if r is None:
            print(f"{seed_dir}: no checkpoint or logits, skipped")
            continue
        rows.append({"seed": os.path.basename(seed_dir)[4:], **r})
        print(f"{seed_dir}: tau {r['tau']:.1f} | macro-F1 {r['raw_macro_f1']:.3f} -> "
              f"{r['macro_f1']:.3f} | AUC {r['raw_macro_auc_ovr']:.3f} -> {r['macro_auc_ovr']:.3f}")
    if not rows:
        raise SystemExit(f"no usable seeds under {args.run_dir}")

    out = os.path.join(args.run_dir, "tau_norm.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for m in ("macro_f1", "macro_auc_ovr", "accuracy"):
        raw, adj = (np.array([r[k] for r in rows]) for k in (f"raw_{m}", m))
        print(f"{m:14s} raw {raw.mean():.3f}±{raw.std():.3f} -> tau-norm {adj.mean():.3f}±{adj.std():.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
