"""R2 and R3: the RR x 30 runs.

R2  Chapman, plain cross-entropy with RR x 30, under the CE arm's settings and under the L4 arm's
    (stage-one) settings, paired against the same procedure at RR x 1: the CE arm and the L4
    arm's banked stage-one models. AFIB is the class at stake. Also probes L3 for mean RR and RR
    variability (ridge R^2, as in P1 / X3), each model fed RR at its own scale.
R3  SPH, class-balanced sampling with the CE arm's settings on RR x 30, paired against CE on
    RR x 30 (ce@ce-arm-rr-x30 in analysis/mechanisms/runs/) and against CBS at RR x 1 (cbs@ce).

Decision rules were fixed before the runs.

  python analysis/paper/r23_rr.py [--no_probe]
Writes out/r23_rr.{csv,txt}. Probes use GPU 1 under a 20 GB cap (levels.gpu()).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import paper_utils as S
from paper_utils import U


def model_in(d, seed):
    hits = sorted(glob.glob(os.path.join(d, f"seed{seed}", "best_model_*.pt")))
    return hits[-1] if hits else None


def r2_settings():
    """label -> (reference logits loader, reference model path, new run dir)"""
    jp = lambda tag, s: U.find_run("chapman", tag, s)
    return {
        "CE-arm settings": (lambda s: S.grid_logits("chapman", "none_none", s),
                            lambda s: jp("none_none", s)["model"],
                            os.path.join(S.PAPER_RUNS, "chapman", "ce@ce-arm-rr-x30")),
        "L4-arm settings": (lambda s: S.stage1_logits("chapman", "offline-penultimate-q0.50_none", s),
                            lambda s: jp("offline-penultimate-q0.50_none", s)["stage1"],
                            os.path.join(S.PAPER_RUNS, "chapman", "ce@L4-arm-rr-x30")),
    }


def ci(a, b):
    m, h, _ = U.paired(a, b)
    return m, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_probe", action="store_true")
    args = ap.parse_args()
    device = None
    if not args.no_probe:
        import levels as L
        from t3_settings_vs_method import probe_rr
        device = L.gpu()
    os.makedirs(S.OUT, exist_ok=True)
    rows, lines = [], []

    # ---- R2
    ds = "chapman"
    k = U.load_cache(ds)["num_classes"]
    for label, (ref_logits, ref_model, new_dir) in r2_settings().items():
        for seed in U.SEEDS:
            cnt = S.grid_logits(ds, "none_none", seed)["natural_train_counts"].astype(float)
            for scale, z, path in ((1, ref_logits(seed), ref_model(seed)),
                                   (30, S.run_logits(new_dir, seed), model_in(new_dir, seed))):
                if z is None:
                    print("missing", label, scale, seed)
                    continue
                r = dict(item="R2", dataset=ds, settings=label, rr_scale=scale, seed=seed,
                         **S.summarise(z, cnt, ds, k))
                if device is not None and path:
                    r["r2_rr_mean"], r["r2_rr_cv"] = probe_rr(ds, seed, path, scale, device, both=True)
                rows.append(r)

    # ---- R3
    ds = "sph"
    k = U.load_cache(ds)["num_classes"]
    r3 = {"CE, RR x 30": os.path.join(S.MECH_RUNS, ds, "ce@ce-arm-rr-x30"),
          "CBS, RR x 1": os.path.join(S.MECH_RUNS, ds, "cbs@ce"),
          "CBS, RR x 30": os.path.join(S.PAPER_RUNS, ds, "cbs@ce-arm-rr-x30")}
    for seed in U.SEEDS:
        cnt = S.grid_logits(ds, "none_none", seed)["natural_train_counts"].astype(float)
        for label, d in r3.items():
            z = S.run_logits(d, seed)
            if z is None:
                print("missing", label, seed)
                continue
            r = dict(item="R3", dataset=ds, settings=label, rr_scale=30 if "30" in label else 1,
                     seed=seed, **S.summarise(z, cnt, ds, k))
            if device is not None and label == "CBS, RR x 30" and model_in(d, seed):
                r["r2_rr_mean"], r["r2_rr_cv"] = probe_rr(ds, seed, model_in(d, seed), 30, device,
                                                          both=True)
            rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(S.OUT, "r23_rr.csv"), index=False)

    # ---- R2 summary and decision
    lines.append("R2. Chapman, cross-entropy, RR x 30 against RR x 1 under the same settings. "
                 "Paired within seed, 95% half-width.")
    mets = ["f1", "f1_sup", "auc_sup", "ap_sup", "f1_AFIB", "auc_AFIB", "ap_AFIB", "r2_rr_mean", "r2_rr_cv"]
    hits, nulls, drops = [], [], []
    for label in r2_settings():
        x = df[(df["item"] == "R2") & (df.settings == label)].set_index(["rr_scale", "seed"]).sort_index()
        have = [m for m in mets if m in x.columns]
        lines.append(f"\n  {label}: means\n    " +
                     x.groupby(level=0)[have].mean().round(3).to_string().replace("\n", "\n    "))
        if len(x.loc[30]) < 5:
            lines.append("    RR x 30 runs incomplete")
            continue
        parts = []
        for m in have:
            mm, h = ci(x.loc[30][m].values, x.loc[1][m].values)
            parts.append(f"{m} {mm:+.3f}±{h:.3f}")
        lines.append("    x30 - x1: " + " | ".join(parts))
        da, ha = ci(x.loc[30]["f1_AFIB"].values, x.loc[1]["f1_AFIB"].values)
        df1, hf1 = ci(x.loc[30]["f1"].values, x.loc[1]["f1"].values)
        if da >= 0.10 and da - ha > 0:
            hits.append(label)
        if abs(da) < 0.05 and da - ha <= 0 <= da + ha:
            nulls.append(label)
        if df1 + hf1 < 0:
            drops.append(label)
    if hits:
        rule = f"AFIB F1 >= +0.10 with interval excluding zero under {', '.join(hits)} -> timing mechanism stated for both ECG datasets"
    elif len(nulls) == 2:
        rule = "No change in either setting -> the timing effect is SPH-specific; Chapman's stage-one differences not due to RR scale"
    else:
        rule = "Between the written rows -> report the per-setting changes as they are"
    if drops:
        rule += f"; macro-F1 falls under {', '.join(drops)} -> RR scaling is not a general fix"
    lines.append("\n  R2 decision rule: " + rule)

    # ---- R3 summary and decision
    lines.append("\nR3. SPH, class-balanced sampling on RR x 30 (CE-arm settings).")
    x = df[df["item"] == "R3"].set_index(["settings", "seed"]).sort_index()
    m3 = ["f1", "f1_sup", "auc_sup", "ap_sup", "f1_C", "ap_C", "f1_D", "ap_D", "r2_rr_mean", "r2_rr_cv"]
    have = [m for m in m3 if m in x.columns]
    lines.append("  means\n    " + x.groupby(level=0)[have].mean().round(3).to_string().replace("\n", "\n    "))
    if len(x.loc["CBS, RR x 30"]) == 5:
        for ref in ("CE, RR x 30", "CBS, RR x 1"):
            parts = []
            for m in [m for m in have if not m.startswith("r2_")]:
                mm, h = ci(x.loc["CBS, RR x 30"][m].values, x.loc[ref][m].values)
                parts.append(f"{m} {mm:+.3f}±{h:.3f}")
            lines.append(f"  CBS RR x 30 - {ref}: " + " | ".join(parts))
        d, h = ci(x.loc["CBS, RR x 30"]["f1_sup"].values, x.loc["CE, RR x 30"]["f1_sup"].values)
        if d >= 0.03 and d - h > 0:
            rule = "supported delta >= +0.03, interval excluding zero -> rebalancing adds on top of a timing-aware encoder"
        elif abs(d) < 0.02:
            rule = "|supported delta| < 0.02 -> once the encoder integrates timing, rebalancing adds nothing on the supported classes"
        elif d <= -0.03:
            rule = "supported delta <= -0.03 -> rebalancing hurts a timing-aware encoder"
        else:
            rule = "between the written rows -> report as it is"
        lines.append(f"  R3 decision rule (supported delta {d:+.3f}±{h:.3f}): {rule}")
    else:
        lines.append("  R3 runs incomplete")

    txt = "\n".join(lines)
    with open(os.path.join(S.OUT, "r23_rr.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
