"""T2: retrain everything above L2 (sequence LSTM, attention, fc, classifier) on fixed encoders.

Is the two-stage L2 result limited by its retraining budget, by re-initialisation, or by the
fill? For each dataset and seed:

  encoder   l2_s1   the stage-one model of the two-stage L2 arm (weak on SPH)
            l4_s1   the stage-one model of the two-stage L4 arm (a good cross-entropy model)
            otf     the final on-the-fly L2 model
  fill      none, ros (random oversampling), smote (interpolation); q = 0.50, the resamplers
            and seed train.py uses
  budget    reinit-5k, reinit-20k (optimizer steps from re-initialised layers; the two-stage
            arms got at most about 5k), warm-5k (5k steps starting from the encoder's own
            trained layers)

One recipe: Adam, batch 128 (records of one beat count per batch, as train.py batches),
weight decay 1e-4, dropout 0.5 before the classifier, gradient clipping at 1, learning rate
halved five times over the budget, validation macro-F1 checked 20 times per run and the best
checkpoint kept. The learning rate is chosen once per dataset on the tuning seed (50): the L4
arm's seed-50 stage-one model, ros fill, reinit-5k, by validation macro-F1.

Reported per configuration: test macro-F1 (all, supported), rhythm-class F1, and how well mean
RR can be read from the retrained L3 (ridge fitted on validation records, scored on test),
against the encoder's own values. Writes out/t2_l2_retrain.csv; resumes if interrupted.

  python analysis/mechanisms/t2_l2_retrain.py
"""
import contextlib
import copy
import io
import os

import numpy as np
import pandas as pd
import torch

import mech_utils as U
import levels as L
import synth_sets as S
from resamplers.latent_smote import smote_latent_segments
from resamplers.random_oversample import oversample_latent_segments
from t1_head_refits import seed50_stage1

FILLS = ("none", "ros", "smote")
BUDGETS = (("reinit-5k", "reinit", 5000), ("reinit-20k", "reinit", 20000), ("warm-5k", "warm", 5000))
LRS = (3e-4, 1e-3)
BATCH, WD, DROPOUT, N_EVAL = 128, 1e-4, 0.5, 20
RHYTHM = {"sph": ("C", "D"), "chapman": ("AFIB",)}


def encoder_paths(ds, seed):
    return {"l2_s1": U.find_run(ds, U.arm_tag("offline", "segment", "0.50"), seed)["stage1"],
            "l4_s1": U.find_run(ds, U.arm_tag("offline", "penultimate", "0.50"), seed)["stage1"],
            "otf": U.find_run(ds, U.arm_tag("online", "segment", "0.50"), seed)["model"]}


def fold(ds, seed, path, part, device):
    idx = U.load_split(ds, seed)[("train", "val", "test").index(part)]
    records = U.load_cache(ds)["records"]
    return {"seg": S._segments(ds, seed, path, part, device),
            "rr": [np.asarray(records[i][1], dtype=np.float32) for i in idx],
            "y": np.array([int(records[i][2]) for i in idx])}


def filled(tr, fill, seed):
    records = list(zip(tr["seg"], tr["rr"], tr["y"].tolist()))
    with contextlib.redirect_stdout(io.StringIO()):
        if fill == "ros":
            records = oversample_latent_segments(records, q=0.5, random_state=seed)
        elif fill == "smote":
            records = smote_latent_segments(records, k_neighbors=5, q=0.5, random_state=seed)
    return records


def buckets(records, device):
    """Per beat count: (h (n, S, D), rr (n, S), y (n,)) on the GPU, and each bucket's share."""
    by_len = {}
    for h, rr, y in records:
        by_len.setdefault(len(h), []).append((h, rr, y))
    out, sizes = [], []
    for recs in by_len.values():
        out.append((torch.from_numpy(np.stack([r[0] for r in recs]).astype(np.float32)).to(device),
                    torch.from_numpy(np.stack([r[1] for r in recs]).astype(np.float32)).to(device),
                    torch.tensor([int(r[2]) for r in recs], device=device)))
        sizes.append(len(recs))
    return out, np.array(sizes) / sum(sizes)


def l3_of(model, fold_, device):
    """L3 record vectors of a fold from its L2 sequences."""
    out = [None] * len(fold_["seg"])
    by_len = {}
    for i, h in enumerate(fold_["seg"]):
        by_len.setdefault(len(h), []).append(i)
    with torch.no_grad():
        for idxs in by_len.values():
            h = torch.from_numpy(np.stack([fold_["seg"][i] for i in idxs])).to(device)
            r = torch.from_numpy(np.stack([fold_["rr"][i] for i in idxs])).to(device)
            v = model._sequence_encode(h, r)[0].cpu().numpy()
            for pos, i in enumerate(idxs):
                out[i] = v[pos]
    return np.stack(out)


def rr_r2(model, va, te, device):
    """R^2 on test of a ridge read-out of mean RR from L3, fitted on validation records."""
    xv, xt = l3_of(model, va, device), l3_of(model, te, device)
    tv = np.array([r.mean() for r in va["rr"]])
    tt = np.array([r.mean() for r in te["rr"]])
    mu, sd = xv.mean(0), xv.std(0).clip(min=1e-6)
    xv, xt = (xv - mu) / sd, (xt - mu) / sd
    w = np.linalg.solve(xv.T @ xv + 1.0 * len(xv) * np.eye(xv.shape[1]), xv.T @ (tv - tv.mean()))
    return float(1 - ((tt - (xt @ w + tv.mean())) ** 2).sum() / ((tt - tt.mean()) ** 2).sum())


def retrain(model, records, va, lr, init, steps, seed, device, k):
    model = copy.deepcopy(model)
    for p in model.parameters():
        p.requires_grad = False
    head = model.modules_after("segment")
    params = [p for m in head for p in m.parameters()]
    for p in params:
        p.requires_grad = True
    torch.manual_seed(seed)
    if init == "reinit":
        for m in head:
            for sub in m.modules():
                if hasattr(sub, "reset_parameters"):
                    sub.reset_parameters()
    model.dropout.p = DROPOUT
    opt = torch.optim.Adam(params, lr=lr, weight_decay=WD)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, steps // 5), gamma=0.5)
    data, share = buckets(records, device)
    rng = np.random.default_rng(seed)
    best, best_state, curve = -1.0, None, []
    every = max(1, steps // N_EVAL)
    model.train()
    for step in range(1, steps + 1):
        h, rr, y = data[rng.choice(len(data), p=share)]
        idx = torch.from_numpy(rng.integers(0, len(y), size=min(BATCH, len(y)))).to(device)
        loss = torch.nn.functional.cross_entropy(
            model.forward_from(h[idx], depth="segment", rr=rr[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % every == 0:
            pred = L.forward_from(model, va["seg"], "segment", device, rr=va["rr"]).argmax(1)
            f = U.macro_f1(va["y"], pred, k)
            curve.append(f)
            if f > best:
                best, best_state = f, [copy.deepcopy(m.state_dict()) for m in head]
            model.train()
    for m, st in zip(head, best_state):
        m.load_state_dict(st)
    return model.eval(), best, int(np.argmax(curve) + 1) * every


def choose_lr(ds, device, k):
    path = seed50_stage1(ds)
    tr, va = fold(ds, 50, path, "train", device), fold(ds, 50, path, "val", device)
    model = L.load_model(path, device)
    recs = filled(tr, "ros", 50)
    scores = {lr: retrain(model, recs, va, lr, "reinit", 5000, 50, device, k)[1] for lr in LRS}
    return max(scores, key=scores.get), scores


def main():
    device = L.gpu(cap_gb=20)
    out_path = os.path.join(U.OUT, "t2_l2_retrain.csv")
    rows = pd.read_csv(out_path).to_dict("records") if os.path.exists(out_path) else []
    seen = {(r["dataset"], r["seed"], r["encoder"]) for r in rows}
    for ds in ("chapman", "sph"):
        k = U.load_cache(ds)["num_classes"]
        names, sup = U.class_names(ds), U.supported_classes(ds)
        lr, sc = choose_lr(ds, device, k)
        print(f"{ds}: learning rate {lr} (seed-50 validation F1 "
              f"{ {a: round(b, 3) for a, b in sc.items()} })", flush=True)
        for seed in U.SEEDS:
            for enc, path in encoder_paths(ds, seed).items():
                if (ds, seed, enc) in seen:
                    continue
                parts = {p: fold(ds, seed, path, p, device) for p in ("train", "val", "test")}
                model = L.load_model(path, device)
                te, va = parts["test"], parts["val"]

                def score(m):
                    pred = L.forward_from(m, te["seg"], "segment", device, rr=te["rr"]).argmax(1)
                    _, r_, f_, _ = U.per_class_prf(te["y"], pred, k)
                    row = dict(f1=f_.mean(), f1_sup=f_[sup].mean(), recall=r_.mean(),
                               rr_r2=rr_r2(m, va, te, device))
                    row.update({f"f1_{c}": f_[names.index(c)] for c in RHYTHM[ds]})
                    return row

                own = {f"own_{a}": b for a, b in score(model).items()}
                new = []
                for fill in FILLS:
                    recs = filled(parts["train"], fill, seed)
                    for label, init, steps in BUDGETS:
                        m, val_f1, best_step = retrain(model, recs, va, lr, init, steps, seed, device, k)
                        new.append(dict(dataset=ds, seed=seed, encoder=enc, fill=fill, budget=label,
                                        val_f1=val_f1, best_step=best_step, **score(m), **own))
                        del m
                    del recs
                rows += new
                pd.DataFrame(rows).to_csv(out_path, index=False)
                del model, parts
                torch.cuda.empty_cache()
                print(f"L2 retrain {ds} seed {seed} {enc} done", flush=True)
    summarize(pd.DataFrame(rows))


def summarize(df):
    pd.set_option("display.width", 250, "display.max_rows", 400)
    out = []
    for key, g in df.groupby(["dataset", "encoder", "budget", "fill"], sort=False):
        g = g.sort_values("seed")
        row = dict(zip(["dataset", "encoder", "budget", "fill"], key), own_sup=g.own_f1_sup.mean(),
                   f1_sup=g.f1_sup.mean(), own_rr_r2=g.own_rr_r2.median(), rr_r2=g.rr_r2.median(),
                   best_step=g.best_step.mean())
        for m in ("f1_sup", "f1") + tuple(c for c in g.columns if c.startswith("f1_") and c != "f1_sup"):
            d, h, _ = U.paired(g[m].values, g[f"own_{m}"].values)
            row[f"d_{m}"] = f"{d:+.3f}±{h:.3f}"
        out.append(row)
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(U.OUT, "t2_summary.csv"), index=False)
    for ds, g in out.groupby("dataset", sort=False):
        print(f"\nT2 {ds}: L2 retraining against the encoder's own model (paired, 95% half-width)")
        print(g.dropna(axis=1, how="all").round(3).to_string(index=False))
    rows = []
    piv = df.pivot_table(index=["dataset", "encoder", "budget", "seed"], columns="fill", values="f1_sup")
    for key, g in piv.groupby(level=[0, 1, 2], sort=False):
        row = dict(zip(["dataset", "encoder", "budget"], key))
        for a, b in (("smote", "ros"), ("ros", "none"), ("smote", "none")):
            d, h, _ = U.paired(g[a].values, g[b].values)
            row[f"{a}-{b}"] = f"{d:+.3f}±{h:.3f}"
        rows.append(row)
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(U.OUT, "t2_fill_contrasts.csv"), index=False)
    print("\nT2. Fill contrasts, supported-class macro-F1 (paired within seed)")
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()
