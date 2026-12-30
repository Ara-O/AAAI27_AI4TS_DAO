"""P3 (with baselines): do synthetic samples land in other classes' regions?

For each depth (L2, L3, L4), encoder (see synth_sets.py) and seed, at q = 0.50:

  kNN definition   a synthetic sample is labelled by the vote of its k nearest real training
                   records, its two parents excluded; violation = the vote is not its class.
                   Real baseline: each real training record, itself excluded (leave-one-out).
                   k in {1, 5, 10, 20}; spaces: the full standardized representation and the
                   32-component PCA search space. (At L2 the representation is the beat summary,
                   the space the L2 neighbour search uses.)
  head definition  violation = the model's own downstream layers predict another class.
                   Real baselines: validation records (unseen) and training records (seen).

Real rates are averaged with the synthetic samples' class mix, so excess = synthetic - real
compares like with like. Reported overall and per supported class, 95% CI over 5 seeds.

Writes out/p3_purity.csv.
  python analysis/mechanisms/p3_purity.py
"""
import os

import numpy as np
import pandas as pd
import torch

import mech_utils as U
import levels as L
import synth_sets as S
from resamplers.latent_smote import fit_search_basis

KS = (1, 5, 10, 20)


def knn_votes(ref, ref_y, qry, n_class, device, exclude=None, chunk=2048):
    """Vote of the k nearest reference points for each query, for every k in KS. `exclude` is
    an (n_query, m) array of reference positions to leave out per query."""
    ref_t = torch.as_tensor(ref, device=device)
    y_t = torch.as_tensor(ref_y, device=device)
    out = {k: [] for k in KS}
    kmax = max(KS)
    for s in range(0, len(qry), chunk):
        d = torch.cdist(torch.as_tensor(qry[s:s + chunk], device=device), ref_t)
        if exclude is not None:
            ex = torch.as_tensor(exclude[s:s + chunk], device=device)
            d.scatter_(1, ex, float("inf"))
        nb = y_t[d.topk(kmax, largest=False).indices]            # (n, kmax) labels, nearest first
        for k in KS:
            votes = torch.nn.functional.one_hot(nb[:, :k], n_class).sum(1)
            out[k].append(votes.argmax(1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def mix_weighted(viol, y, mix):
    """Mean violation over classes, weighted by the synthetic class mix `mix` {class: share}."""
    return float(sum(w * viol[y == c].mean() for c, w in mix.items() if (y == c).any()))


def main():
    device = L.gpu(cap_gb=30)
    rows = []
    for ds in U.DATASETS:
        names, sup = U.class_names(ds), U.supported_classes(ds)
        k_cls = len(names)
        for depth in U.LATENT_DEPTHS:
            for enc in S.ENCODERS:
                if depth == "penultimate" and enc == "good_ce":
                    continue          # identical to "frozen" at L4
                for seed in U.SEEDS:
                    s = S.load(ds, seed, depth, enc, device)
                    tr, p = s["train"], s["pairs"]
                    y, cls = tr["y"], p["cls"]
                    mix = {int(c): float((cls == c).mean()) for c in np.unique(cls)}
                    base = dict(dataset=ds, depth=U.DEPTH_OF[depth], encoder=enc, seed=seed)
                    # --- kNN definition, two spaces
                    scaler, pca = fit_search_basis(tr["x"], 32, seed)
                    full_r, full_s = scaler.transform(tr["x"]), scaler.transform(s["syn_x"])
                    spaces = {"full": (full_r, full_s),
                              "pca32": (pca.transform(full_r), pca.transform(full_s))}
                    for space, (xr, xs) in spaces.items():
                        xr, xs = xr.astype(np.float32), xs.astype(np.float32)
                        v_syn = knn_votes(xr, y, xs, k_cls, device,
                                          exclude=np.stack([p["parent_a"], p["parent_b"]], 1))
                        v_real = knn_votes(xr, y, xr, k_cls, device,
                                           exclude=np.arange(len(xr))[:, None])
                        for k in KS:
                            vs, vr = v_syn[k] != cls, v_real[k] != y
                            row = dict(base, definition=f"knn_{space}", k=k,
                                       synth=vs.mean(), real=mix_weighted(vr, y, mix))
                            for c in sup:
                                if c in mix:
                                    row[f"synth_{names[c]}"] = vs[cls == c].mean()
                                    row[f"real_{names[c]}"] = vr[y == c].mean()
                            rows.append(row)
                    # --- head definition
                    val = S.fold(ds, seed, depth, enc, "val", device)
                    pred_syn = S.downstream(s, depth, s["syn_x"], device,
                                            seg=s.get("syn_seg"), rr=s.get("syn_rr"))
                    vs = pred_syn != cls
                    vv = val["logits"].argmax(1) != val["y"]
                    vt = tr["logits"].argmax(1) != y
                    row = dict(base, definition="head", k=0, synth=vs.mean(),
                               real=mix_weighted(vv, val["y"], mix),
                               real_train=mix_weighted(vt, y, mix))
                    for c in sup:
                        if c in mix:
                            row[f"synth_{names[c]}"] = vs[cls == c].mean()
                            row[f"real_{names[c]}"] = vv[val["y"] == c].mean()
                            row[f"real_train_{names[c]}"] = vt[y == c].mean()
                    rows.append(row)
                    del s
                    torch.cuda.empty_cache()
                    pd.DataFrame(rows).to_csv(os.path.join(U.OUT, "p3_purity.csv"), index=False)
                print(f"purity {ds} {depth} {enc}", flush=True)
    df = pd.DataFrame(rows)
    df["excess"] = df.synth - df.real
    df.to_csv(os.path.join(U.OUT, "p3_purity.csv"), index=False)

    pd.set_option("display.width", 250, "display.max_rows", 400)
    out = []
    for key, g in df.groupby(["dataset", "definition", "k", "depth", "encoder"], sort=False):
        m, h = U.mean_ci(g.excess)
        out.append(dict(zip(["dataset", "definition", "k", "depth", "encoder"], key),
                        synth=g.synth.mean(), real=g.real.mean(),
                        real_train=g.real_train.mean() if "real_train" in g else np.nan,
                        excess=m, ci=h))
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(U.OUT, "p3_summary.csv"), index=False)
    show = out[(out.definition == "head") | (out.k == 10)]
    print("\nP3. Violation rates (class-mix matched); excess = synthetic - real, 95% CI half-width "
          "over 5 seeds. kNN rows are k = 10; all k are in out/p3_summary.csv")
    print(show.round(3).to_string(index=False))
    print("\nk sensitivity (kNN, full space): excess by k")
    kk = out[out.definition == "knn_full"].pivot_table(
        index=["dataset", "depth", "encoder"], columns="k", values="excess", sort=False)
    print(kk.round(3).to_string())


if __name__ == "__main__":
    main()
