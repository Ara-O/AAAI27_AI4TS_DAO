"""TR1 (no training): how much does beat truncation remove?

When L1 and L2 interpolation blend two records of different beat counts, both are cut to the
shorter one's count before blending (resamplers/smote.py smote_depth1, latent_smote.py
_latent_recordwise, online_smote.py step). So does the duplication twin of R1, since only
lambda changed. L3 and L4 blend one vector per record and never truncate.

For every synthetic sample of the arms that truncate (q = 0.50, seeds 0-4):
  L1 interpolation / duplication   rebuilt exactly: the neighbour graph and the draws of
                                   smote_depth1 are a function of the training fold and the
                                   seed (no synthesis log exists); --verify checks the rebuild
                                   against smote_depth1 itself
  two-stage L2 interpolation       grid synthesis log (offline-segment-q0.50)
  on-the-fly L2 interpolation      grid synthesis log (online-segment-q0.50, all 25 epochs)
  on-the-fly L2 duplication        R1 synthesis log (dup@online-segment)
it takes both parents' beat counts n_a, n_b from the cache and the synthetic count
S = min(n_a, n_b). The "dominant" parent is the one lambda leans to (a if lambda < 0.5); for
duplication it is the copied record.

Per arm and class:
  shorter_share   share of synthetic samples with fewer beats than their dominant parent
  lost_mean       mean beats removed from the dominant parent (all synthetic samples)
  lost_frac       mean share of the dominant parent's beats removed
  lost_if_cut     median beats removed among the samples that were cut
  len_real, len_syn   mean beat count of the class's real training records and synthetic ones
  len_auc         P(a synthetic record has fewer beats than a real one of its class), ties
                  half; 0.5 = same length distribution (a beat-count AUC)
  cut_exposure    share of the class's training samples that are synthetic AND cut (per epoch
                  for on-the-fly arms: synthetic made per epoch against real records per epoch)

Part B (from saved logits): on SPH, L1 and on-the-fly L4 share one settings file, and only L1
truncates. L1 - on-the-fly L4, interpolation and duplication (R1), supported macro-F1 and per
supported class, paired within seed. Depth and integration differ too, so this bounds the
effect of truncation on the headline numbers rather than isolating it. (On Chapman the two
arms have different settings files.)

  python analysis/paper/tr1_truncation_amount.py [--verify]
Writes out/tr1_truncation_amount.{csv,txt}.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import paper_utils as S
from paper_utils import U
from resamplers.smote import _class_neighbour_index, _target_counts

Q = 0.5
K = 5
ARMS = ["L1 interpolation", "L1 duplication", "two-stage L2 interpolation",
        "on-the-fly L2 interpolation", "on-the-fly L2 duplication"]
OTF = "-q0.50-a1-k5-cap4-pc1_none"


def l1_draws(ds, seed, alpha):
    """The (class, parent_a, parent_b, lambda) of every synthetic record smote_depth1 makes for
    this fold, as cache record indices, by replaying its loop (same neighbour graph, same RNG
    calls in the same order)."""
    recs = U.load_cache(ds)["records"]
    tr, _, _ = U.load_split(ds, seed)
    rng = np.random.default_rng(seed)
    by_cls, members = {}, {}
    for pos in tr:
        beats, rr, label = recs[pos]
        by_cls.setdefault(label, []).append((beats, rr))
        members.setdefault(label, []).append(int(pos))
    targets = _target_counts({c: len(r) for c, r in by_cls.items()}, Q)
    out = []
    for cls, records in by_cls.items():
        n_needed = targets[cls] - len(records)
        if n_needed <= 0 or len(records) < 2:
            continue
        idx, k_eff = _class_neighbour_index(records, beat_shape=(300, 12), k_neighbors=K,
                                            pca_components=32, random_state=seed)
        for _ in range(n_needed):
            i = int(rng.integers(0, len(records)))
            j = int(idx[i, rng.integers(1, k_eff + 1)])
            lam = float(np.float32(rng.beta(alpha, alpha)))
            out.append((int(cls), members[cls][i], members[cls][j], lam))
    a = np.array(out, dtype=object)
    return dict(cls=a[:, 0].astype(int), a=a[:, 1].astype(int), b=a[:, 2].astype(int),
                lam=a[:, 3].astype(float), epoch=np.zeros(len(a), int))


def log_draws(path):
    with np.load(path) as z:
        return dict(cls=z["cls"], a=z["parent_a_record"], b=z["parent_b_record"],
                    lam=z["lam"].astype(float),
                    epoch=z["epoch"] if "epoch" in z.files else np.zeros(len(z["cls"]), int))


def draws(ds, arm, seed):
    if arm == "L1 interpolation":
        return l1_draws(ds, seed, 1.0)
    if arm == "L1 duplication":
        return l1_draws(ds, seed, 0.001)
    if arm == "two-stage L2 interpolation":
        return log_draws(U.find_run(ds, "offline-segment-q0.50_none", seed)["synth"])
    if arm == "on-the-fly L2 interpolation":
        return log_draws(U.find_run(ds, "online-segment" + OTF, seed)["synth"])
    d = os.path.join(S.PAPER_RUNS, ds, "dup@online-segment", f"seed{seed}")
    hits = [f for f in os.listdir(d) if f.startswith("synth_")]
    return log_draws(os.path.join(d, hits[0]))


def verify(ds="chapman", seed=0):
    """Rebuild check: smote_depth1's own synthetic beat counts against the replay's min(n_a, n_b)."""
    from resamplers.smote import smote_depth1
    recs = U.load_cache(ds)["records"]
    tr, _, _ = U.load_split(ds, seed)
    train = [recs[i] for i in tr]
    nb = np.array([len(r[1]) for r in recs])
    for alpha in (1.0, 0.001):
        syn = smote_depth1(train, k_neighbors=K, q=Q, random_state=seed, alpha=alpha)[len(train):]
        got = np.array([len(r[1]) for r in syn])
        d = l1_draws(ds, seed, alpha)
        want = np.minimum(nb[d["a"]], nb[d["b"]])
        ok = len(got) == len(want) and (got == want).all()
        # the blend itself: first synthetic record against its replayed parents
        P, Q_ = recs[d["a"][0]], recs[d["b"][0]]
        s = int(want[0])
        lam = np.float32(d["lam"][0])
        blend_ok = np.allclose(syn[0][0], P[0][:s] + lam * (Q_[0][:s] - P[0][:s]))
        print(f"verify {ds} seed {seed} alpha {alpha}: {len(got)} synthetic, beat counts "
              f"{'match' if ok else 'DIFFER'}, first blend {'matches' if blend_ok else 'DIFFERS'}")


def summarise():
    rows = []
    for ds in U.DATASETS:
        recs = U.load_cache(ds)["records"]
        nb = np.array([len(r[1]) for r in recs])
        lab = np.array([int(r[2]) for r in recs])
        names = U.class_names(ds)
        sup = set(U.supported_classes(ds))
        for seed in U.SEEDS:
            tr, _, _ = U.load_split(ds, seed)
            for arm in ARMS:
                d = draws(ds, arm, seed)
                na, nbb = nb[d["a"]], nb[d["b"]]
                s = np.minimum(na, nbb)
                dom = np.where(d["lam"] < 0.5, na, nbb)
                lost = dom - s
                n_ep = len(np.unique(d["epoch"]))
                for c in np.unique(d["cls"]):
                    m = d["cls"] == c
                    real = nb[tr][lab[tr] == c]
                    syn = s[m]
                    t = np.r_[np.zeros(len(real)), np.ones(len(syn))]
                    auc = roc_auc_score(t, -np.r_[real, syn]) if len(real) and len(syn) else np.nan
                    cut = lost[m] > 0
                    syn_per_ep = m.sum() / n_ep
                    rows.append(dict(
                        dataset=ds, arm=arm, seed=seed, cls=names[c], supported=c in sup,
                        n_real=len(real), n_syn_per_epoch=syn_per_ep,
                        shorter_share=cut.mean(), lost_mean=lost[m].mean(),
                        lost_frac=(lost[m] / dom[m]).mean(),
                        lost_if_cut=np.median(lost[m][cut]) if cut.any() else 0.0,
                        len_real=real.mean(), len_syn=syn.mean(), len_auc=auc,
                        cut_exposure=syn_per_ep * cut.mean() / (len(real) + syn_per_ep)))
    return pd.DataFrame(rows)


def report(df):
    pd.set_option("display.width", 250)
    cols = ["n_syn_per_epoch", "shorter_share", "lost_mean", "lost_frac", "lost_if_cut",
            "len_real", "len_syn", "len_auc", "cut_exposure"]
    out = ["TR1. Beat truncation in the arms that truncate (q = 0.50). Means over seeds 0-4.", ""]
    for ds in U.DATASETS:
        x = df[df.dataset == ds]
        # pooled over oversampled classes, each class weighted by its synthetic count
        w = x.assign(wt=x.n_syn_per_epoch)
        pooled = w.groupby(["arm", "seed"]).apply(
            lambda g: pd.Series({c: np.average(g[c], weights=g.wt) for c in
                                 ["shorter_share", "lost_mean", "lost_frac", "len_auc"]}),
            include_groups=False).groupby("arm").mean().reindex(ARMS).round(3)
        out += [f"{ds}: all oversampled classes (weighted by synthetic count)",
                "  " + pooled.to_string().replace("\n", "\n  "), ""]
        sup = x[x.supported].groupby(["arm", "cls"], sort=False)[cols].mean()
        sup = sup.reindex(ARMS, level=0).round(3)
        out += [f"{ds}: supported oversampled classes",
                "  " + sup.to_string().replace("\n", "\n  "), ""]
    return out


def same_settings_check():
    ds = "sph"
    k = U.load_cache(ds)["num_classes"]
    sup, names = U.supported_classes(ds), U.class_names(ds)
    # a run folder (mechanism / paper runs) or a grid tag
    arms = {"CE": os.path.join(S.MECH_RUNS, ds, "ce@L1-interp+otf-L4"),
            "L1 interpolation": "offline-raw-q0.50_none",
            "L1 duplication": os.path.join(S.PAPER_RUNS, ds, "dup@offline-raw"),
            "on-the-fly L4 interpolation": "online-penultimate" + OTF,
            "on-the-fly L4 duplication": os.path.join(S.PAPER_RUNS, ds, "dup@online-penultimate")}
    f1, pc = {a: [] for a in arms}, {a: [] for a in arms}
    for seed in U.SEEDS:
        for a, src in arms.items():
            z = S.run_logits(src, seed) if os.path.isdir(src) else S.grid_logits(ds, src, seed)
            pred = z["test_logits"].argmax(1)
            f1[a].append(U.macro_f1(z["test_y"], pred, k, sup))
            pc[a].append(U.per_class_prf(z["test_y"], pred, k)[2])
    out = ["Part B. SPH, one settings file (L1 truncates, on-the-fly L4 does not): "
           "supported macro-F1, mean over seeds",
           "  " + "  ".join(f"{a} {np.mean(v):.3f}" for a, v in f1.items())]
    for fill in ("interpolation", "duplication"):
        a, b = f"L1 {fill}", f"on-the-fly L4 {fill}"
        m, h, _ = U.paired(np.array(f1[a]), np.array(f1[b]))
        d = np.array(pc[a]) - np.array(pc[b])
        out += [f"  {a} - {b}: supported F1 {m:+.3f} ± {h:.3f}",
                "    per supported class F1: " + "  ".join(
                    f"{names[c]} {d[:, c].mean():+.3f}" for c in sup)]
    return out + [""]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true",
                   help="check the L1 rebuild against smote_depth1 on Chapman seed 0 and stop")
    args = p.parse_args()
    if args.verify:
        verify()
        return
    os.makedirs(S.OUT, exist_ok=True)
    df = summarise()
    df.to_csv(os.path.join(S.OUT, "tr1_truncation_amount.csv"), index=False)
    txt = "\n".join(report(df) + same_settings_check())
    with open(os.path.join(S.OUT, "tr1_truncation_amount.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
