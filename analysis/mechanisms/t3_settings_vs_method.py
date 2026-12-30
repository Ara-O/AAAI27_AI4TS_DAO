"""T3 and X2: read the training runs of run_training.py and set them against the grid.

T3  For each settings file: cross-entropy trained with it, against the method arm that was
    tuned to it. method - CE at equal settings is what the method adds; CE(settings) - CE arm
    is what the settings add. Also class-balanced sampling under the CE arm's settings.
X2  Cross-entropy with a weak SPH setting and the RR input multiplied by 10 or 30, against the
    same setting at scale 1 (the CE arm; the L3 arm's stage-one models). With --probe, also
    how well mean RR reads out linearly from L3 of the new models (uses p1_probes.py).

All differences are paired within seed, 95% t-interval over 5 seeds.
Writes out/t3_settings_vs_method.csv, out/x2_rr_rescaling.csv.

  python analysis/mechanisms/t3_settings_vs_method.py [--probe]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import mech_utils as U
from run_training import RUNS
from s1_stage_one import stage1_logits

# settings name in runs/ -> grid arms tuned to that file (label, tag)
T3 = {
    "sph": {
        "ce@L1-interp+otf-L4": [("L1 interpolation", U.arm_tag("offline", "raw")),
                                ("on-the-fly L4", U.arm_tag("online", "penultimate"))],
        "ce@otf-L2": [("on-the-fly L2", U.arm_tag("online", "segment"))],
        "ce@cbs": [("class-balanced sampling", U.arm_tag("cbs"))],
    },
    "chapman": {
        "ce@L1-interp": [("L1 interpolation", U.arm_tag("offline", "raw"))],
        "ce@otf-L2+L3": [("on-the-fly L2", U.arm_tag("online", "segment")),
                         ("on-the-fly L3", U.arm_tag("online", "sequence"))],
        "ce@otf-L4": [("on-the-fly L4", U.arm_tag("online", "penultimate"))],
        "ce@cbs": [("class-balanced sampling", U.arm_tag("cbs"))],
    },
}
RHYTHM = {"sph": ("C", "D"), "chapman": ("AFIB",)}


def new_run(ds, name, seed):
    d = os.path.join(RUNS, ds, name, f"seed{seed}")
    hits = [f for f in glob.glob(os.path.join(d, "logits_*.npz"))]
    if not hits:
        return None
    with np.load(sorted(hits)[-1]) as z:
        return {k: z[k] for k in z.files}


def scores(z, ds):
    k = U.load_cache(ds)["num_classes"]
    names, sup = U.class_names(ds), U.supported_classes(ds)
    _, r, f, _ = U.per_class_prf(z["test_y"], z["test_logits"].argmax(1), k)
    out = {"f1": f.mean(), "f1_sup": f[sup].mean(), "recall": r.mean()}
    out.update({f"f1_{c}": f[names.index(c)] for c in RHYTHM[ds]})
    return out


def table(ds, name_or_tag, new):
    rows = []
    for seed in U.SEEDS:
        z = new_run(ds, name_or_tag, seed) if new else U.load_logits(U.find_run(ds, name_or_tag, seed))
        if z is None:
            return None
        rows.append(scores(z, ds))
    return pd.DataFrame(rows)


def diff(a, b, m):
    d, h, _ = U.paired(a[m].values, b[m].values)
    return f"{d:+.3f} ± {h:.3f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    pd.set_option("display.width", 250, "display.max_rows", 200)
    rows = []
    for ds in U.DATASETS:
        ce_arm = table(ds, "none_none", new=False)
        rows.append(dict(dataset=ds, settings="CE arm's own", run="cross-entropy (the CE arm)",
                         f1=ce_arm.f1.mean(), f1_sup=ce_arm.f1_sup.mean()))
        cbs_ce = table(ds, "cbs@ce", new=True)
        if cbs_ce is not None:
            rows.append(dict(dataset=ds, settings="CE arm's own", run="class-balanced sampling",
                             f1=cbs_ce.f1.mean(), f1_sup=cbs_ce.f1_sup.mean(),
                             method_minus_ce=diff(cbs_ce, ce_arm, "f1"),
                             method_minus_ce_sup=diff(cbs_ce, ce_arm, "f1_sup"),
                             **{f"d_{c}": diff(cbs_ce, ce_arm, f"f1_{c}") for c in RHYTHM[ds]}))
        for name, arms in T3[ds].items():
            ce = table(ds, name, new=True)
            if ce is None:
                continue
            rows.append(dict(dataset=ds, settings=name[3:], run="cross-entropy",
                             f1=ce.f1.mean(), f1_sup=ce.f1_sup.mean(),
                             settings_minus_ce_arm=diff(ce, ce_arm, "f1"),
                             settings_minus_ce_arm_sup=diff(ce, ce_arm, "f1_sup")))
            for label, tag in arms:
                m = table(ds, tag, new=False)
                rows.append(dict(dataset=ds, settings=name[3:], run=label,
                                 f1=m.f1.mean(), f1_sup=m.f1_sup.mean(),
                                 method_minus_ce=diff(m, ce, "f1"),
                                 method_minus_ce_sup=diff(m, ce, "f1_sup"),
                                 **{f"d_{c}": diff(m, ce, f"f1_{c}") for c in RHYTHM[ds]}))
    t3 = pd.DataFrame(rows)
    t3.to_csv(os.path.join(U.OUT, "t3_settings_vs_method.csv"), index=False)
    print("T3. Test macro-F1 (_sup = supported classes). method_minus_ce: the method against "
          "cross-entropy with the same settings. settings_minus_ce_arm: cross-entropy with these "
          "settings against the CE arm.")
    for ds, g in t3.groupby("dataset", sort=False):
        print(f"\n{ds}")
        print(g.drop(columns="dataset").dropna(axis=1, how="all").fillna("").round(3).to_string(index=False))

    # ---- X2
    ds = "sph"
    rows = []
    base = {"ce-arm": table(ds, "none_none", new=False)}
    s1 = [scores(stage1_logits(ds, U.arm_tag("offline", "sequence", "0.50"), s), ds) for s in U.SEEDS]
    base["L3-arm"] = pd.DataFrame(s1)
    probes = {}
    if args.probe:
        import levels as L
        import p1_probes as P
        device = L.gpu(cap_gb=20)
        old = pd.read_csv(os.path.join(U.OUT, "p1_probes.csv"))
        old = old[(old.dataset == ds) & (old.level == "L3")]
        probes[("ce-arm", 1)] = old[old.kind == "CE arm"].sort_values("seed").r2_rr_mean.values
        probes[("L3-arm", 1)] = old[(old.kind == "stage one") & (old.arm_depth == "L3")].sort_values("seed").r2_rr_mean.values
    for label in ("ce-arm", "L3-arm"):
        b = base[label]
        row = dict(settings=label, rr_scale=1, f1=b.f1.mean(), f1_sup=b.f1_sup.mean(),
                   f1_C=b.f1_C.mean(), f1_D=b.f1_D.mean())
        if args.probe:
            row["l3_rr_r2"] = np.median(probes[(label, 1)])
        rows.append(row)
        for scale in (10, 30):
            name = f"ce@{label}-rr-x{scale}"
            t = table(ds, name, new=True)
            if t is None:
                continue
            row = dict(settings=label, rr_scale=scale, f1=t.f1.mean(), f1_sup=t.f1_sup.mean(),
                       f1_C=t.f1_C.mean(), f1_D=t.f1_D.mean(),
                       d_f1=diff(t, b, "f1"), d_f1_sup=diff(t, b, "f1_sup"),
                       d_C=diff(t, b, "f1_C"), d_D=diff(t, b, "f1_D"))
            if args.probe:
                r2 = []
                for seed in U.SEEDS:
                    path = glob.glob(os.path.join(RUNS, ds, name, f"seed{seed}", "best_model_*.pt"))[0]
                    r2.append(probe_rr(ds, seed, path, scale, device))
                row["l3_rr_r2"] = np.median(r2)
            rows.append(row)
    x2 = pd.DataFrame(rows)
    x2.to_csv(os.path.join(U.OUT, "x2_rr_rescaling.csv"), index=False)
    print("\nX2 (SPH). Cross-entropy with a weak setting, RR input multiplied by rr_scale; d_ = "
          "paired difference from scale 1")
    print(x2.fillna("").round(3).to_string(index=False))


def probe_rr(ds, seed, path, scale, device, both=False):
    """R^2 of a ridge read-out of mean RR (in seconds) from L3 of a model trained on scaled RR.
    The model must be fed RR at the scale it was trained with. With both=True, returns
    (R^2 for mean RR, R^2 for RR variability = std / mean)."""
    import torch
    import levels as L
    import p1_probes as P
    model = L.load_model(path, device)
    split = dict(zip(("train", "val", "test"), U.load_split(ds, seed)))
    records = U.load_cache(ds)["records"]
    x, t, cv = {}, {}, {}
    for part, idx in split.items():
        from data.utils.dataset_class import ECGDataset
        data = ECGDataset([(records[i][0], records[i][1] * scale, records[i][2]) for i in idx])
        x[part] = torch.as_tensor(L.encode(model, data, device, depths=("sequence",))["sequence"],
                                  device=device)
        targets = P.rr_targets(ds, idx)
        t[part] = torch.as_tensor(targets[0], device=device)
        cv[part] = torch.as_tensor(targets[1], device=device)
    mu, sd = x["train"].mean(0), x["train"].std(0).clamp(min=1e-6)
    x = {k: (v - mu) / sd for k, v in x.items()}
    r2 = P.ridge_r2(x["train"], t["train"], x["val"], t["val"], x["test"], t["test"])
    if not both:
        return r2
    return r2, P.ridge_r2(x["train"], cv["train"], x["val"], cv["val"], x["test"], cv["test"])


if __name__ == "__main__":
    main()
