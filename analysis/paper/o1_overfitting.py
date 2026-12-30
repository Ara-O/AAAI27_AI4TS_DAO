"""O1 (no training): does RR x 30, or oversampling, win by
overfitting? And what does "RR x 30" do to the numbers the model sees?

Part A. RR statistics per class, from the training caches: per record, mean RR (seconds) and RR
variability (std / mean, the quantity the L3 probes read out), at x 1 and what x 30 makes of them.

Part B. Fit diagnostics for the runs the paper compares, from data that already exists:
  - the per-epoch training log (train.py prints train loss / accuracy and validation loss /
    accuracy / macro-F1 every epoch, and keeps the epoch with the best validation macro-F1);
  - the saved validation and test logits of the kept model.
Per run and seed:
  best_epoch     epoch whose checkpoint was kept (best validation macro-F1 of 25)
  loss_gap       validation loss - training loss at that epoch (natural-distribution batches
                 only; NaN where training batches were rebalanced, see TRAIN_REBALANCED)
  val_loss_rise  validation loss at epoch 25 - its minimum over the 25 epochs
  sel_gap_sup    validation - test supported-class macro-F1 of the kept model: how much the
                 choice of checkpoint on validation flatters it (the test set is used for
                 nothing else)
  test_nll       test cross-entropy of the kept model, from its logits
Paired within seed: RR x 30 - RR x 1 under the same settings, and method - CE under the same
settings (R1 / T3 pairs).

Training loss in the log is averaged over the epoch with dropout on, so it overstates the
eval-mode training loss; it does so equally for both runs of a pair.

  python analysis/paper/o1_overfitting.py [--no_rr]
Writes out/o1_overfitting.{csv,txt} and out/o1_curves.csv (per-epoch losses of every run above).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

import paper_utils as S
from paper_utils import U

sys.path.insert(0, os.path.join(S.REPO, "analysis", "mechanisms"))
import curves  # noqa: E402  (training-log parser)

OTF = "-q0.50-a1-k5-cap4-pc1_none"
# (label, source, name). source: grid = grid run; stage1 = the banked stage-one
# model of a grid two-stage arm (curve = that log's 25 end-to-end epochs); mech / paper = runs
# under analysis/mechanisms/runs or analysis/paper/runs.
GROUPS = {
    "sph": {
        "CE-arm settings, RR scale": [
            ("CE, RR x1", "grid", "none_none"),
            ("CE, RR x10", "mech", "ce@ce-arm-rr-x10"),
            ("CE, RR x30", "mech", "ce@ce-arm-rr-x30")],
        "L3-arm settings, RR scale": [
            ("CE, RR x1", "stage1", "offline-sequence-q0.50_none"),
            ("CE, RR x30", "mech", "ce@L3-arm-rr-x30")],
        "CE-arm settings, class-balanced sampling": [
            ("CBS, RR x1", "mech", "cbs@ce"),
            ("CBS, RR x30", "paper", "cbs@ce-arm-rr-x30")],
        "L1 / on-the-fly L4 settings": [
            ("CE", "mech", "ce@L1-interp+otf-L4"),
            ("L1 interpolation", "grid", "offline-raw-q0.50_none"),
            ("L1 duplication", "paper", "dup@offline-raw"),
            ("on-the-fly L4 interpolation", "grid", "online-penultimate" + OTF),
            ("on-the-fly L4 duplication", "paper", "dup@online-penultimate")],
        "on-the-fly L2 settings": [
            ("CE", "mech", "ce@otf-L2"),
            ("on-the-fly L2 interpolation", "grid", "online-segment" + OTF),
            ("on-the-fly L2 duplication", "paper", "dup@online-segment")],
    },
    "chapman": {
        "CE-arm settings, RR scale": [
            ("CE, RR x1", "grid", "none_none"),
            ("CE, RR x30", "paper", "ce@ce-arm-rr-x30")],
        "L4-arm settings, RR scale": [
            ("CE, RR x1", "stage1", "offline-penultimate-q0.50_none"),
            ("CE, RR x30", "paper", "ce@L4-arm-rr-x30")],
        "L1 settings": [
            ("CE", "mech", "ce@L1-interp"),
            ("L1 interpolation", "grid", "offline-raw-q0.50_none"),
            ("L1 duplication", "paper", "dup@offline-raw")],
        "on-the-fly L4 settings": [
            ("CE", "mech", "ce@otf-L4"),
            ("on-the-fly L4 interpolation", "grid", "online-penultimate" + OTF),
            ("on-the-fly L4 duplication", "paper", "dup@online-penultimate")],
    },
}
# Runs whose logged training loss comes from rebalanced batches (synthetic or duplicated
# records in the training set, or a class-balanced sampler), so it is not comparable with
# validation loss. On-the-fly runs log the loss of the real records only (train.py).
TRAIN_REBALANCED = ("CBS", "L1 interpolation", "L1 duplication")


def locate(ds, source, name, seed):
    """(log path, logits dict) of one run."""
    if source in ("grid", "stage1"):
        log = curves.log_for(ds, name, seed)
        z = S.grid_logits(ds, name, seed) if source == "grid" else S.stage1_logits(ds, name, seed)
        return log, z
    root = S.MECH_RUNS if source == "mech" else S.PAPER_RUNS
    d = os.path.join(root, ds, name)
    log = os.path.join(d, f"seed{seed}", "job.log")
    return (log if os.path.exists(log) else None), S.run_logits(d, seed)


def nll(logits, y):
    z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def part_b():
    rows, curve_rows = [], []
    for ds, groups in GROUPS.items():
        k = U.load_cache(ds)["num_classes"]
        sup = U.supported_classes(ds)
        for group, runs in groups.items():
            for label, source, name in runs:
                for seed in U.SEEDS:
                    log, z = locate(ds, source, name, seed)
                    if log is None or z is None:
                        print("missing", ds, group, label, seed, log is None, z is None)
                        continue
                    ep = [r for r in curves.parse(log)[0] if r["phase"] == "stage1"]
                    if len(ep) != 25:
                        print("unexpected epoch count", ds, label, seed, len(ep))
                        continue
                    curve_rows += [dict(dataset=ds, group=group, run=label, seed=seed,
                                        epoch=r["epoch"], train_loss=r["train_loss"],
                                        val_loss=r["val_loss"], val_f1=r["val_f1"]) for r in ep]
                    best = max(ep, key=lambda r: r["val_f1"])        # first maximum, as train.py
                    vmin = min(r["val_loss"] for r in ep)
                    rebal = label.startswith(TRAIN_REBALANCED)
                    vf = U.macro_f1(z["val_y"], z["val_logits"].argmax(1), k)
                    tf = U.macro_f1(z["test_y"], z["test_logits"].argmax(1), k)
                    vs = U.macro_f1(z["val_y"], z["val_logits"].argmax(1), k, sup)
                    ts = U.macro_f1(z["test_y"], z["test_logits"].argmax(1), k, sup)
                    rows.append(dict(
                        dataset=ds, group=group, run=label, seed=seed,
                        best_epoch=best["epoch"], log_val_f1=best["val_f1"],
                        train_loss=best["train_loss"], val_loss=best["val_loss"],
                        loss_gap=np.nan if rebal else best["val_loss"] - best["train_loss"],
                        train_acc=best["train_acc"], val_acc=best["val_acc"],
                        val_loss_rise=ep[-1]["val_loss"] - vmin,
                        val_f1=vf, test_f1=tf, sel_gap=vf - tf,
                        val_f1_sup=vs, test_f1_sup=ts, sel_gap_sup=vs - ts,
                        test_nll=nll(z["test_logits"], z["test_y"]),
                        train_rebalanced=rebal))
    pd.DataFrame(curve_rows).to_csv(os.path.join(S.OUT, "o1_curves.csv"), index=False)
    return pd.DataFrame(rows)


def report_b(df):
    cols = ["best_epoch", "train_loss", "val_loss", "loss_gap", "val_loss_rise",
            "val_f1_sup", "test_f1_sup", "sel_gap_sup", "test_f1", "test_nll"]
    out = ["Part B. Fit diagnostics of the kept model (mean over 5 seeds). loss_gap is NaN where "
           "training batches were rebalanced.", ""]
    pd.set_option("display.width", 250)
    for ds in GROUPS:
        for group, runs in GROUPS[ds].items():
            x = df[(df.dataset == ds) & (df.group == group)]
            if x.empty:
                continue
            m = x.groupby("run", sort=False)[cols].mean().round(3)
            out += [f"{ds} | {group}", "  " + m.to_string().replace("\n", "\n  ")]
            base = runs[0][0]
            for label, _, _ in runs[1:]:
                a = x[x.run == label].set_index("seed").sort_index()
                b = x[x.run == base].set_index("seed").sort_index()
                if len(a) < 5 or len(b) < 5:
                    continue
                parts = []
                for c in ("loss_gap", "val_loss_rise", "sel_gap_sup", "test_nll", "test_f1_sup"):
                    if a[c].isna().any() or b[c].isna().any():
                        continue
                    mm, h, _ = U.paired(a[c].values, b[c].values)
                    parts.append(f"{c} {mm:+.3f}±{h:.3f}")
                out.append(f"  {label} - {base}: " + " | ".join(parts))
            out.append("")
    return out


def part_a():
    out = ["Part A. RR per record, by class (median over training-cache records; seconds).", ""]
    rows = []
    for ds in GROUPS:
        cache = U.load_cache(ds)
        inv = {v: kk for kk, v in cache["class_mapping"].items()}
        for beats, rr, y in cache["records"]:
            rr = np.asarray(rr, dtype=float)
            if len(rr) < 3:
                continue
            m = rr.mean()
            rows.append(dict(dataset=ds, cls=inv[int(y)], n_beats=len(rr), rr_mean=m,
                             rr_std=rr.std(), rr_cv=rr.std() / m,
                             rr_maxjump=np.abs(np.diff(rr)).max()))
    d = pd.DataFrame(rows)
    for ds in GROUPS:
        g = d[d.dataset == ds].groupby("cls")[["n_beats", "rr_mean", "rr_std", "rr_cv", "rr_maxjump"]]
        t = g.median().round(3)
        t.insert(0, "records", g.size())
        t["rr_mean_x30"] = (t.rr_mean * 30).round(1)
        t["rr_std_x30"] = (t.rr_std * 30).round(2)
        out += [ds, "  " + t.to_string().replace("\n", "\n  "), ""]
    return out, d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no_rr", action="store_true", help="skip Part A")
    args = p.parse_args()
    os.makedirs(S.OUT, exist_ok=True)
    lines = []
    if not args.no_rr:
        a_lines, _ = part_a()
        lines += a_lines
    df = part_b()
    df.to_csv(os.path.join(S.OUT, "o1_overfitting.csv"), index=False)
    lines += report_b(df)
    txt = "\n".join(lines)
    with open(os.path.join(S.OUT, "o1_overfitting.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
