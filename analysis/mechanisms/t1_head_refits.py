"""T1: refit the layers above L3 and above L4 on fixed encoders, with three fills.

Does the fill matter once the encoder is fixed, and does the depth? For each dataset and seed:

  encoder   ce_arm   the cross-entropy baseline arm's model
            l3_s1    the stage-one model of the two-stage L3 arm
            l4_s1    the stage-one model of the two-stage L4 arm
            otf      the final on-the-fly model at the depth being refitted
  depth     L3 (fc and classifier retrained) or L4 (classifier retrained)
  fill      none (natural training fold), ros (random oversampling), smote (interpolation);
            both at q = 0.50 with the resamplers train.py uses and the run's seed
  init      reinit (layers re-initialised, as two-stage does) or warm (start from the encoder's
            own trained layers)

One retraining recipe for everything: Adam, batch 256, weight decay 1e-4, dropout 0.5 before
the classifier, learning rate halved every 5 epochs, up to 40 epochs, the epoch with the best
validation macro-F1 kept (patience 10), as train.py selects. The learning rate is chosen once
per dataset and depth on the tuning seed (50), on the L4 arm's seed-50 stage-one model with
the ros fill, by validation macro-F1. Test is scored once per configuration.

Reported: test macro-F1 (all and supported classes) against the encoder's own score, paired
within seed. Writes out/t1_head_refits.csv.

  python analysis/mechanisms/t1_head_refits.py
"""
import contextlib
import copy
import glob
import io
import os

import numpy as np
import pandas as pd
import torch

import mech_utils as U
import levels as L
from resamplers.latent_smote import smote_latent
from resamplers.random_oversample import oversample_latent

DEPTHS = ("sequence", "penultimate")
FILLS = ("none", "ros", "smote")
INITS = ("reinit", "warm")
LRS = (3e-4, 1e-3, 3e-3)
EPOCHS, PATIENCE, BATCH, WD, DROPOUT = 40, 10, 256, 1e-4, 0.5


def encoder_paths(ds, seed, depth):
    return {"ce_arm": U.find_run(ds, "none_none", seed)["model"],
            "l3_s1": U.find_run(ds, U.arm_tag("offline", "sequence", "0.50"), seed)["stage1"],
            "l4_s1": U.find_run(ds, U.arm_tag("offline", "penultimate", "0.50"), seed)["stage1"],
            "otf": U.find_run(ds, U.arm_tag("online", depth, "0.50"), seed)["model"]}


def filled(x, y, fill, seed):
    with contextlib.redirect_stdout(io.StringIO()):
        if fill == "ros":
            return oversample_latent(x, y, q=0.5, random_state=seed)
        if fill == "smote":
            return smote_latent(x, y, k_neighbors=5, q=0.5, random_state=seed)
    return x, y


def refit(model, depth, xtr, ytr, xva, yva, lr, init, seed, device, k):
    """Retrain the layers above `depth`; returns the model at its best validation epoch."""
    model = copy.deepcopy(model)
    for p in model.parameters():
        p.requires_grad = False
    head = model.modules_after(depth)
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
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
    xtr_t = torch.as_tensor(xtr, dtype=torch.float32, device=device)
    ytr_t = torch.as_tensor(ytr, dtype=torch.long, device=device)
    xva_t = torch.as_tensor(xva, dtype=torch.float32, device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, stale = -1.0, None, 0
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(xtr_t), generator=gen).to(device)
        for s in range(0, len(perm), BATCH):
            idx = perm[s:s + BATCH]
            loss = torch.nn.functional.cross_entropy(model.forward_from(xtr_t[idx], depth=depth), ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            f = U.macro_f1(yva, model.forward_from(xva_t, depth=depth).argmax(1).cpu().numpy(), k)
        if f > best:
            best, stale = f, 0
            best_state = [copy.deepcopy(m.state_dict()) for m in head]
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    for m, st in zip(head, best_state):
        m.load_state_dict(st)
    return model.eval(), best


def seed50_stage1(ds):
    hits = glob.glob(os.path.join(U.ROOT, ds, U.arm_tag("offline", "penultimate", "0.50"),
                                  "stage1", "stage1_*_seed50.pt"))
    return hits[0]


def choose_lr(ds, depth, device, k):
    path = seed50_stage1(ds)
    tr = L.cached_reps(ds, 50, path, "train", device)
    va = L.cached_reps(ds, 50, path, "val", device)
    model = L.load_model(path, device)
    x, y = filled(tr[depth], tr["y"], "ros", 50)
    scores = {lr: refit(model, depth, x, y, va[depth], va["y"], lr, "reinit", 50, device, k)[1]
              for lr in LRS}
    return max(scores, key=scores.get), scores


def main():
    device = L.gpu(cap_gb=20)
    rows = []
    for ds in U.DATASETS:
        k = U.load_cache(ds)["num_classes"]
        sup = U.supported_classes(ds)
        lrs = {}
        for depth in DEPTHS:
            lrs[depth], sc = choose_lr(ds, depth, device, k)
            print(f"{ds} {depth}: learning rate {lrs[depth]} (seed-50 validation F1 "
                  f"{ {a: round(b, 3) for a, b in sc.items()} })", flush=True)
        for seed in U.SEEDS:
            for depth in DEPTHS:
                for enc, path in encoder_paths(ds, seed, depth).items():
                    parts = {p: L.cached_reps(ds, seed, path, p, device) for p in ("train", "val", "test")}
                    model = L.load_model(path, device)
                    yte = parts["test"]["y"]
                    own = parts["test"]["logits"].argmax(1)
                    base = dict(dataset=ds, seed=seed, depth=U.DEPTH_OF[depth], encoder=enc,
                                own_f1=U.macro_f1(yte, own, k), own_f1_sup=U.macro_f1(yte, own, k, sup))
                    xte = torch.as_tensor(parts["test"][depth], device=device)
                    for fill in FILLS:
                        x, y = filled(parts["train"][depth], parts["train"]["y"], fill, seed)
                        for init in INITS:
                            m, val_f1 = refit(model, depth, x, y, parts["val"][depth],
                                              parts["val"]["y"], lrs[depth], init, seed, device, k)
                            with torch.no_grad():
                                pred = m.forward_from(xte, depth=depth).argmax(1).cpu().numpy()
                            p_, r_, f_, _ = U.per_class_prf(yte, pred, k)
                            rows.append(dict(base, fill=fill, init=init, val_f1=val_f1,
                                             f1=f_.mean(), f1_sup=f_[sup].mean(), recall=r_.mean()))
                    del model
            pd.DataFrame(rows).to_csv(os.path.join(U.OUT, "t1_head_refits.csv"), index=False)
            print(f"refits {ds} seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(U.OUT, "t1_head_refits.csv"), index=False)
    summarize(df)


def summarize(df):
    pd.set_option("display.width", 250, "display.max_rows", 400)
    out = []
    for key, g in df.groupby(["dataset", "encoder", "depth", "init", "fill"], sort=False):
        g = g.sort_values("seed")
        d, h, _ = U.paired(g.f1_sup.values, g.own_f1_sup.values)
        d2, h2, _ = U.paired(g.f1.values, g.own_f1.values)
        out.append(dict(zip(["dataset", "encoder", "depth", "init", "fill"], key),
                        own_sup=g.own_f1_sup.mean(), f1_sup=g.f1_sup.mean(), d_sup=d, ci_sup=h,
                        own=g.own_f1.mean(), f1=g.f1.mean(), d_all=d2, ci_all=h2,
                        recall=g.recall.mean()))
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(U.OUT, "t1_summary.csv"), index=False)
    print("\nT1. Refit score against the encoder's own (paired, 95% half-width); "
          "_sup = supported classes")
    print(out.round(3).to_string(index=False))
    # fill contrasts on the same encoder, depth and init
    rows = []
    piv = df.pivot_table(index=["dataset", "encoder", "depth", "init", "seed"], columns="fill",
                         values=["f1", "f1_sup"])
    for key, g in piv.groupby(level=[0, 1, 2, 3], sort=False):
        row = dict(zip(["dataset", "encoder", "depth", "init"], key))
        for a, b in (("smote", "ros"), ("ros", "none"), ("smote", "none")):
            for m in ("f1_sup", "f1"):
                d, h, _ = U.paired(g[(m, a)].values, g[(m, b)].values)
                row[f"{a}-{b} {m}"] = f"{d:+.3f}±{h:.3f}"
        rows.append(row)
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(U.OUT, "t1_fill_contrasts.csv"), index=False)
    print("\nT1. Fill contrasts on the same encoder (paired within seed)")
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()
