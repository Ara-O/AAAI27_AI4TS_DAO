"""S1 + S2: what the stage-one models score, and how much retraining changes it.

S1  Every banked stage-one model (two-stage L2-L4, 3 q, 5 seeds, 2 datasets = 90) is evaluated on
    validation and test. Reported: final minus stage one, paired within seed, per depth and q,
    for macro-F1 (all classes and supported classes) and per supported class. cRT is paired
    with the L4 q = 0.50 stage-one models it was retrained from.
S2  The CE-on-natural-data configurations of a dataset (the CE arm and the stage-one models of
    the L2, L3, L4 arms; all the same procedure with different tuned settings): spread between
    configurations against spread between seeds.

Writes out/stage1_logits/*.npz, out/s1_stage_one.csv, out/s1_deltas.csv, out/s2_ce_configs.csv.

  python analysis/mechanisms/s1_stage_one.py
"""
import os

import numpy as np
import pandas as pd

import mech_utils as U

S1_DIR = os.path.join(U.OUT, "stage1_logits")


def stage1_logits(ds, tag, seed, device=None):
    """Validation and test logits of one banked stage-one model (cached on disk)."""
    path = os.path.join(S1_DIR, f"{ds}_{tag}_seed{seed}.npz")
    if not os.path.exists(path):
        import levels as L
        os.makedirs(S1_DIR, exist_ok=True)
        run = U.find_run(ds, tag, seed)
        model = L.load_model(run["stage1"], device)
        _, val_idx, test_idx = U.load_split(ds, seed)
        out = {}
        for part, idx in (("val", val_idx), ("test", test_idx)):
            reps = L.encode(model, L.dataset(ds, idx), device, depths=(), logits=True)
            out[f"{part}_logits"], out[f"{part}_y"] = reps["logits"], reps["y"]
        np.savez_compressed(path, **out)
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def scores(z, ds, part="test"):
    k = U.load_cache(ds)["num_classes"]
    names, sup = U.class_names(ds), U.supported_classes(ds)
    y, pred = z[f"{part}_y"], z[f"{part}_logits"].argmax(1)
    p, r, f, _ = U.per_class_prf(y, pred, k)
    out = {"f1": f.mean(), "f1_sup": f[sup].mean(), "recall": r.mean(), "acc": (y == pred).mean()}
    for c in sup:
        out[f"f1_{names[c]}"] = f[c]
        out[f"rec_{names[c]}"] = r[c]
    return out


def main():
    import levels as L
    device = L.gpu()
    rows = []
    for ds in U.DATASETS:
        for d in U.LATENT_DEPTHS:
            for q in U.QS:
                tag = U.arm_tag("offline", d, q)
                for seed in U.SEEDS:
                    s1 = stage1_logits(ds, tag, seed, device)
                    fin = U.load_logits(U.find_run(ds, tag, seed))
                    for part in ("val", "test"):
                        a, b = scores(s1, ds, part), scores(fin, ds, part)
                        rows.append(dict(dataset=ds, depth=U.DEPTH_OF[d], q=q, seed=seed, part=part,
                                         **{f"s1_{k}": v for k, v in a.items()},
                                         **{f"fin_{k}": v for k, v in b.items()}))
                print(f"evaluated {ds} {tag}", flush=True)
        # cRT: retrained from the L4 q=0.50 stage-one models
        for seed in U.SEEDS:
            s1 = stage1_logits(ds, U.arm_tag("offline", "penultimate", "0.50"), seed, device)
            fin = U.load_logits(U.find_run(ds, U.arm_tag("crt"), seed))
            for part in ("val", "test"):
                a, b = scores(s1, ds, part), scores(fin, ds, part)
                rows.append(dict(dataset=ds, depth="L4-cRT", q="-", seed=seed, part=part,
                                 **{f"s1_{k}": v for k, v in a.items()},
                                 **{f"fin_{k}": v for k, v in b.items()}))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(U.OUT, "s1_stage_one.csv"), index=False)

    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 40)
    # ---- S1: paired retrain deltas on test
    out = []
    t = df[df.part == "test"]
    for (ds, depth, q), g in t.groupby(["dataset", "depth", "q"], sort=False):
        g = g.sort_values("seed")
        row = dict(dataset=ds, depth=depth, q=q, s1_f1=g.s1_f1.mean(), s1_sd=g.s1_f1.std(),
                   fin_f1=g.fin_f1.mean(), fin_sd=g.fin_f1.std())
        for m in [c[3:] for c in g.columns if c.startswith("s1_")]:
            mean, half, _ = U.paired(g[f"fin_{m}"], g[f"s1_{m}"])
            row[f"d_{m}"], row[f"ci_{m}"] = mean, half
        out.append(row)
    deltas = pd.DataFrame(out)
    deltas.to_csv(os.path.join(U.OUT, "s1_deltas.csv"), index=False)
    print("\nS1. Test macro-F1: stage one, final, and paired final - stage one (95% CI half-width)")
    print(deltas[["dataset", "depth", "q", "s1_f1", "s1_sd", "fin_f1", "fin_sd", "d_f1", "ci_f1",
                  "d_f1_sup", "ci_f1_sup", "d_recall", "ci_recall"]].round(3).to_string(index=False))
    for ds in U.DATASETS:
        names = [U.class_names(ds)[c] for c in U.supported_classes(ds)]
        cols = [f"d_f1_{n}" for n in names]
        print(f"\nS1. {ds}: per-class F1 change from retraining (supported classes)")
        print(deltas[deltas.dataset == ds][["depth", "q"] + cols].round(3).to_string(index=False))
        cols = [f"s1_f1_{n}" for n in names]
        print(f"S1. {ds}: stage-one per-class test F1 (q = 0.50 runs)")
        print(t[(t.dataset == ds) & (t.q == "0.50")].groupby("depth")[cols].mean().round(3).to_string())

    # ---- S2: identical procedure, different tuned settings
    met = pd.read_csv(os.path.join(U.OUT, "metrics.csv"))
    rows = []
    for ds in U.DATASETS:
        ce = met[(met.dataset == ds) & (met.arm == "none_none")].sort_values("seed")
        cfg = {"CE arm": (ce.test_f1.values, ce.test_f1_sup.values)}
        for depth in ("L2", "L3", "L4"):
            g = t[(t.dataset == ds) & (t.depth == depth) & (t.q == "0.50")].sort_values("seed")
            cfg[f"{depth} arm stage one"] = (g.s1_f1.values, g.s1_f1_sup.values)
        for name, (f1, f1s) in cfg.items():
            rows.append(dict(dataset=ds, config=name, f1=f1.mean(), sd_seeds=f1.std(ddof=1),
                             f1_sup=f1s.mean(), sd_seeds_sup=f1s.std(ddof=1),
                             seeds=" ".join(f"{v:.3f}" for v in f1)))
        allf = np.stack([v[0] for v in cfg.values()])        # (configs, seeds)
        rows.append(dict(dataset=ds, config="RANGE between configs", f1=np.ptp(allf.mean(1)),
                         sd_seeds=np.sqrt(allf.var(axis=1, ddof=1).mean()),
                         f1_sup=np.ptp(np.stack([v[1] for v in cfg.values()]).mean(1))))
        arms = met[met.dataset == ds].groupby("arm").test_f1.mean()
        rows.append(dict(dataset=ds, config="RANGE of the whole results table (29 arms)",
                         f1=arms.max() - arms.min()))
    s2 = pd.DataFrame(rows)
    s2.to_csv(os.path.join(U.OUT, "s2_ce_configs.csv"), index=False)
    print("\nS2. Cross-entropy on natural data under different tuned settings (test macro-F1)")
    print(s2.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
