"""Inventory of the finished grid runs, and one tidy table of their test metrics.

Writes analysis/mechanisms/out/inventory.csv (one row per dataset, arm, seed: which artifacts
exist) and out/metrics.csv (test and validation metrics recomputed from the saved logits,
checked against the macro-F1 train.py reported).

  python analysis/mechanisms/inventory.py
"""
import os

import numpy as np
import pandas as pd

import mech_utils as U


def main():
    os.makedirs(U.OUT, exist_ok=True)
    inv, met = [], []
    for ds in U.DATASETS:
        k = U.load_cache(ds)["num_classes"]
        names = U.class_names(ds)
        sup = U.supported_classes(ds)
        for tag in U.all_tags(ds):
            for seed in U.SEEDS:
                run = U.find_run(ds, tag, seed)
                row = {"dataset": ds, "arm": tag, "seed": seed, "finished": run is not None}
                if run is None:
                    inv.append(row)
                    continue
                row.update(logits=bool(run["logits"]), synth=bool(run["synth"]),
                           model=bool(run["model"]), stage1=bool(run["stage1"]),
                           snapshots=len(run["snapshots"]), attempts=run["n_attempts"])
                inv.append(row)
                if not run["logits"]:
                    continue
                z = U.load_logits(run)
                m = {"dataset": ds, "arm": tag, "seed": seed}
                for part in ("val", "test"):
                    y, pred = z[f"{part}_y"], z[f"{part}_logits"].argmax(1)
                    p, r, f, n = U.per_class_prf(y, pred, k)
                    m[f"{part}_f1"] = f.mean()
                    m[f"{part}_f1_sup"] = f[sup].mean()      # classes with >= 10 test records
                    m[f"{part}_recall"] = r.mean()
                    m[f"{part}_acc"] = (y == pred).mean()
                    for c in range(k):
                        m[f"{part}_f1_{names[c]}"] = f[c]
                        m[f"{part}_rec_{names[c]}"] = r[c]
                        m[f"{part}_prec_{names[c]}"] = p[c]
                        m[f"{part}_npred_{names[c]}"] = int((pred == c).sum())
                m["f1_reported"] = float(z["test_f1_eval"])
                m["f1_mismatch"] = abs(m["test_f1"] - m["f1_reported"])
                met.append(m)
    inv, met = pd.DataFrame(inv), pd.DataFrame(met)
    inv.to_csv(os.path.join(U.OUT, "inventory.csv"), index=False)
    met.to_csv(os.path.join(U.OUT, "metrics.csv"), index=False)

    print(f"{len(inv)} arm-seeds, {int(inv.finished.sum())} finished")
    print("unfinished:", inv[~inv.finished][["dataset", "arm", "seed"]].values.tolist())
    print("largest gap between recomputed and reported test macro-F1:",
          f"{met.f1_mismatch.max():.2e}")
    cols = ["logits", "synth", "model", "stage1", "snapshots"]
    summary = inv[inv.finished].groupby(["dataset", "arm"])[cols].sum().astype(int)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(summary)


if __name__ == "__main__":
    main()
