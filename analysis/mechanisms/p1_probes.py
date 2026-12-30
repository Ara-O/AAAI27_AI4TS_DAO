"""P1 + P2: where is the information for the rhythm classes, and how over-separated are the
frozen training representations?

For each saved model (q = 0.50 runs): the CE arm's models, the stage-one models of the two-stage
L2/L3/L4 arms, the two-stage final models, the on-the-fly final models, and the on-the-fly
snapshots (seeds 0-2), at each level (L2 beat summary, L3, L4):

P1  Linear probes, fitted on training records, regularisation chosen on validation, reported on
    test:
      balanced   multinomial logistic regression with class-balanced weights over all classes;
                 test macro-F1 over supported classes. This is what a rebalanced linear readout
                 can get out of the level.
      per class  one-vs-rest AUC of that probe for the rhythm classes (SPH C, D; Chapman AFIB).
      RR         ridge regression for the record's mean RR and RR coefficient of variation; R^2.
P2  kNN (k = 10, standardized space) class accuracy of training records leave-one-out against
    test records classified by the training records, macro over supported classes. The gap is
    how much better separated the records the encoder was fitted on are.

Writes out/p1_probes.csv.
  python analysis/mechanisms/p1_probes.py
"""
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import mech_utils as U
import levels as L

LEVELS = (("L2", "summary"), ("L3", "sequence"), ("L4", "penultimate"))
RHYTHM = {"sph": ("C", "D"), "chapman": ("AFIB",)}
L2_PENALTIES = (1e-4, 1e-3, 1e-2)     # weight decay of the probe, chosen on validation
RIDGE = (1e-2, 1.0, 1e2)


def fit_logreg(x, y, k, wd, device, iters=100):
    """Class-balanced multinomial logistic regression (L-BFGS, full batch)."""
    torch.manual_seed(U.SEED)
    w = torch.zeros(x.shape[1], k, device=device, requires_grad=True)
    b = torch.zeros(k, device=device, requires_grad=True)
    counts = torch.bincount(y, minlength=k).float().clamp(min=1)
    cw = (len(y) / (k * counts))
    opt = torch.optim.LBFGS([w, b], max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(x @ w + b, y, weight=cw) + wd * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), b.detach()


def ridge_r2(xtr, ttr, xva, tva, xte, tte):
    """Ridge for a scalar target; penalty chosen on validation; test R^2."""
    best = (-np.inf, None)
    xtx = xtr.T @ xtr
    xty = xtr.T @ (ttr - ttr.mean())
    for lam in RIDGE:
        w = torch.linalg.solve(xtx + lam * len(xtr) * torch.eye(xtr.shape[1], device=xtr.device), xty)
        r2 = lambda x, t: float(1 - ((t - (x @ w + ttr.mean())) ** 2).sum() / ((t - t.mean()) ** 2).sum())
        if r2(xva, tva) > best[0]:
            best = (r2(xva, tva), r2(xte, tte))
    return best[1]


def knn_macro(ref, ref_y, qry, qry_y, sup, k=10, loo=False, chunk=2048):
    pred = []
    for s in range(0, len(qry), chunk):
        d = torch.cdist(qry[s:s + chunk], ref)
        if loo:
            d[torch.arange(d.shape[0]), torch.arange(s, s + d.shape[0])] = float("inf")
        nb = ref_y[d.topk(k, largest=False).indices]
        pred.append(torch.nn.functional.one_hot(nb, int(ref_y.max()) + 1).sum(1).argmax(1))
    pred = torch.cat(pred).cpu().numpy()
    return U.macro_f1(qry_y.cpu().numpy(), pred, int(ref_y.max()) + 1, sup)


def rr_targets(ds, idx):
    records = U.load_cache(ds)["records"]
    rr = [np.asarray(records[i][1], dtype=np.float64) for i in idx]
    return (np.array([r.mean() for r in rr], dtype=np.float32),
            np.array([r.std() / max(r.mean(), 1e-9) for r in rr], dtype=np.float32))


def probe_model(ds, seed, path, device, keep=True):
    names, sup = U.class_names(ds), U.supported_classes(ds)
    k = len(names)
    parts = {p: L.cached_reps(ds, seed, path, p, device, keep=keep) for p in ("train", "val", "test")}
    split = dict(zip(("train", "val", "test"), U.load_split(ds, seed)))
    rr = {p: rr_targets(ds, split[p]) for p in parts}
    y = {p: torch.as_tensor(parts[p]["y"], device=device) for p in parts}
    rows = []
    # the model's own output, for reference
    own = {p: U.macro_f1(parts[p]["y"], parts[p]["logits"].argmax(1), k, sup) for p in parts}
    for lv, key in LEVELS:
        x = {p: torch.as_tensor(parts[p][key], device=device) for p in parts}
        mu, sd = x["train"].mean(0), x["train"].std(0).clamp(min=1e-6)
        x = {p: (v - mu) / sd for p, v in x.items()}
        best = (-1, None)
        for wd in L2_PENALTIES:
            w, b = fit_logreg(x["train"], y["train"], k, wd, device)
            f = U.macro_f1(parts["val"]["y"], (x["val"] @ w + b).argmax(1).cpu().numpy(), k, sup)
            if f > best[0]:
                best = (f, (w, b))
        w, b = best[1]
        z = (x["test"] @ w + b)
        prob = torch.softmax(z, 1).cpu().numpy()
        row = dict(level=lv, dim=x["train"].shape[1], own_f1_sup_test=own["test"],
                   own_f1_sup_train=own["train"],
                   probe_f1_sup=U.macro_f1(parts["test"]["y"], z.argmax(1).cpu().numpy(), k, sup),
                   probe_f1_sup_train=U.macro_f1(parts["train"]["y"],
                                                 (x["train"] @ w + b).argmax(1).cpu().numpy(), k, sup))
        for c in RHYTHM[ds]:
            ci = names.index(c)
            row[f"auc_{c}"] = roc_auc_score(parts["test"]["y"] == ci, prob[:, ci])
        for j, t in enumerate(("rr_mean", "rr_cv")):
            tt = {p: torch.as_tensor(rr[p][j], device=device) for p in parts}
            row[f"r2_{t}"] = ridge_r2(x["train"], tt["train"], x["val"], tt["val"], x["test"], tt["test"])
        row["knn_train_loo"] = knn_macro(x["train"], y["train"], x["train"], y["train"], sup, loo=True)
        row["knn_test"] = knn_macro(x["train"], y["train"], x["test"], y["test"], sup)
        rows.append(row)
    return rows


def models(ds):
    """(kind, arm depth, seed, epoch, path) of every model probed."""
    out = []
    for seed in U.SEEDS:
        out.append(("CE arm", "-", seed, 0, U.find_run(ds, "none_none", seed)["model"]))
        for d in U.LATENT_DEPTHS:
            run = U.find_run(ds, U.arm_tag("offline", d, "0.50"), seed)
            out.append(("stage one", U.DEPTH_OF[d], seed, 0, run["stage1"]))
            out.append(("two-stage final", U.DEPTH_OF[d], seed, 0, run["model"]))
            run = U.find_run(ds, U.arm_tag("online", d, "0.50"), seed)
            out.append(("on-the-fly final", U.DEPTH_OF[d], seed, 0, run["model"]))
            if seed <= 2:
                for snap in run["snapshots"]:
                    e = int(snap.split("_epoch")[-1][:-3])
                    out.append(("on-the-fly snapshot", U.DEPTH_OF[d], seed, e, snap))
    return out


def main():
    device = L.gpu(cap_gb=30)
    out_path = os.path.join(U.OUT, "p1_probes.csv")
    done = pd.read_csv(out_path) if os.path.exists(out_path) else pd.DataFrame()
    rows = done.to_dict("records")
    seen = {(r["dataset"], r["path"]) for r in rows}
    for ds in U.DATASETS:
        for kind, depth, seed, epoch, path in models(ds):
            rel = os.path.relpath(path, U.ROOT)
            if (ds, rel) in seen:
                continue
            for r in probe_model(ds, seed, path, device, keep=(kind != "on-the-fly snapshot")):
                rows.append(dict(dataset=ds, kind=kind, arm_depth=depth, seed=seed, epoch=epoch,
                                 path=rel, **r))
            pd.DataFrame(rows).to_csv(out_path, index=False)
            print(f"probed {ds} {kind} {depth} seed {seed} epoch {epoch}", flush=True)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 40)
    fin = df[df.kind != "on-the-fly snapshot"]
    for ds in U.DATASETS:
        g = fin[fin.dataset == ds].dropna(axis=1, how="all")
        cols = [c for c in g.columns if c.startswith(("own_", "probe_", "auc_", "r2_", "knn_"))]
        print(f"\nP1/P2 {ds}: mean over 5 seeds")
        print(g.groupby(["kind", "arm_depth", "level"])[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
