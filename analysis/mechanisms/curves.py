"""Training curves of every finished run, parsed from the job logs.

Writes analysis/mechanisms/out/curves.csv: one row per (dataset, arm, seed, phase, epoch), where
phase is "stage1" (the 25 end-to-end epochs; for single-stage arms this is the whole run) or
"retrain" (two-stage retraining epochs). Also writes out/curve_summary.csv: per run, the best
stage-one validation macro-F1, its epoch, and the best retrain validation macro-F1.

Only the last attempt in a log counts (a retried job appends to the same log).

  python analysis/mechanisms/curves.py
"""
import glob
import os
import re

import pandas as pd

import mech_utils as U

LOGS = os.path.join(U.ROOT, "logs")
EPOCH = re.compile(r"\[Seed (\d+)\] Epoch (\d+)/(\d+) \| Train Loss: ([\d.]+) Acc: ([\d.]+) \| "
                   r"Val Loss: ([\d.]+) Acc: ([\d.]+) Prec: ([\d.]+) Rec: ([\d.]+) F1: ([\d.]+)")
RETRAIN = re.compile(r"\[offline/(\w+)\] retrain epoch (\d+)/(\d+) val_f1=([\d.]+)")
TEST = re.compile(r"\[Seed (\d+)\] Test Loss: [\d.]+ Acc: [\d.]+ Prec: [\d.]+ Rec: [\d.]+ F1: ([\d.]+)")


def log_for(ds, tag, seed):
    """The job log of one run: the local runner's, else the cluster's (array task = seed)."""
    local = os.path.join(LOGS, "local", f"jp_{ds}_run_{tag}_seed{seed}.log")
    if os.path.exists(local):
        return local
    hits = glob.glob(os.path.join(LOGS, f"jp_{ds}_run_{tag}_*_{seed}.out"))
    return sorted(hits)[-1] if hits else None


def parse(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read().replace("\r", "\n")
    text = text.split("=== attempt ")[-1]
    rows, test_f1 = [], None
    for line in text.split("\n"):
        m = EPOCH.search(line)
        if m:
            rows.append(dict(phase="stage1", epoch=int(m.group(2)), train_loss=float(m.group(4)),
                             train_acc=float(m.group(5)), val_loss=float(m.group(6)),
                             val_acc=float(m.group(7)), val_f1=float(m.group(10))))
            continue
        m = RETRAIN.search(line)
        if m:
            rows.append(dict(phase="retrain", epoch=int(m.group(2)), val_f1=float(m.group(4))))
            continue
        m = TEST.search(line)
        if m:
            test_f1 = float(m.group(2))
    return rows, test_f1


def main():
    os.makedirs(U.OUT, exist_ok=True)
    curves, summary, missing = [], [], []
    for ds in U.DATASETS:
        for tag in U.all_tags(ds):
            for seed in U.SEEDS:
                path = log_for(ds, tag, seed)
                if path is None:
                    missing.append((ds, tag, seed))
                    continue
                rows, test_f1 = parse(path)
                for r in rows:
                    curves.append(dict(dataset=ds, arm=tag, seed=seed, **r))
                s1 = [r for r in rows if r["phase"] == "stage1"]
                rt = [r for r in rows if r["phase"] == "retrain"]
                best = max(s1, key=lambda r: r["val_f1"]) if s1 else None
                summary.append(dict(
                    dataset=ds, arm=tag, seed=seed, test_f1_log=test_f1,
                    s1_epochs=len(s1),
                    s1_best_val_f1=best["val_f1"] if best else None,
                    s1_best_epoch=best["epoch"] if best else None,
                    s1_val_f1_ep5=next((r["val_f1"] for r in s1 if r["epoch"] == 5), None),
                    s1_val_f1_ep10=next((r["val_f1"] for r in s1 if r["epoch"] == 10), None),
                    s1_final_train_acc=s1[-1]["train_acc"] if s1 else None,
                    s1_final_train_loss=s1[-1]["train_loss"] if s1 else None,
                    s1_final_val_loss=s1[-1]["val_loss"] if s1 else None,
                    rt_epochs=len(rt),
                    rt_best_val_f1=max((r["val_f1"] for r in rt), default=None),
                    rt_best_epoch=max(rt, key=lambda r: r["val_f1"])["epoch"] if rt else None,
                    rt_first_val_f1=rt[0]["val_f1"] if rt else None))
    pd.DataFrame(curves).to_csv(os.path.join(U.OUT, "curves.csv"), index=False)
    s = pd.DataFrame(summary)
    s.to_csv(os.path.join(U.OUT, "curve_summary.csv"), index=False)
    print(f"{len(s)} runs parsed; no log for {len(missing)}: {missing}")
    pd.set_option("display.width", 220, "display.max_rows", 200)
    cols = ["s1_epochs", "s1_best_val_f1", "s1_best_epoch", "s1_val_f1_ep5", "s1_final_train_acc",
            "rt_epochs", "rt_best_val_f1", "rt_best_epoch", "test_f1_log"]
    print(s.groupby(["dataset", "arm"])[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
