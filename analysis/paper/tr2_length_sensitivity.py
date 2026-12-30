"""TR2 (no training, inference only): did training on truncated synthetic
records teach the models that a shorter record means a minority class?

TR1 shows that in the arms that truncate (L1 and L2), about 40% of synthetic records lose
beats, so synthetic minority records have fewer beats than real ones of their class (beat-count
AUC 0.59-0.66). In a 10 s recording, fewer beats also means a slower apparent rate. If a model
learned "fewer beats -> minority", then shortening a real record should move its prediction
away from the majority class more in those models than in models trained without truncated
records.

Test: every saved model below is run on its seed's test records with the last m beats removed
(m = 1, 2, 3; the head is kept, as truncation keeps P[:S]), on the records with at least 6
beats so every version keeps 3 or more. Per model and m, against the same records uncut:
  d_p_major   mean change in the majority class's softmax probability
  d_pred_major  change in the share of records predicted as the majority class
  flip        share of records whose predicted class changes
  d_f1_sup    change in supported-class macro-F1
Exposed to truncated synthetic records: on-the-fly L2 (interpolation and duplication) and the
retrained two-stage L2 model. Controls at the same settings: the CE model of that settings
file, the on-the-fly L4 arms (rebalanced, never truncated), and two-stage L2 / L3 / L4
stage-one models (the retrained L3 / L4 models were rebalanced without truncation).
Paired within seed: model - its control.

The uncut pass is checked against each run's saved test logits (argmax agreement).
L1 has no saved checkpoints, so it cannot be tested here.

  python analysis/paper/tr2_length_sensitivity.py
GPU 1, capped at 20 GB. Writes out/tr2_length_sensitivity.{csv,txt}.
"""
import glob
import os
import re

import numpy as np
import pandas as pd

import paper_utils as S
from paper_utils import U
import levels as L
from data.utils.dataset_class import ECGDataset

OTF = "-q0.50-a1-k5-cap4-pc1_none"
CUTS = (1, 2, 3)
MIN_BEATS = 6

# group -> [(label, source, name)]; the first entry of each group is the control.
MODELS = {
    "sph": {
        "on-the-fly L2 settings": [("CE", "mech", "ce@otf-L2"),
                                   ("on-the-fly L2 interpolation", "grid", "online-segment" + OTF),
                                   ("on-the-fly L2 duplication", "paper", "dup@online-segment")],
        "on-the-fly L4 settings": [("CE", "mech", "ce@L1-interp+otf-L4"),
                                   ("on-the-fly L4 interpolation", "grid", "online-penultimate" + OTF),
                                   ("on-the-fly L4 duplication", "paper", "dup@online-penultimate")],
    },
    "chapman": {
        "on-the-fly L2 settings": [("CE", "mech", "ce@otf-L2+L3"),
                                   ("on-the-fly L2 interpolation", "grid", "online-segment" + OTF),
                                   ("on-the-fly L2 duplication", "paper", "dup@online-segment")],
        "on-the-fly L4 settings": [("CE", "mech", "ce@otf-L4"),
                                   ("on-the-fly L4 interpolation", "grid", "online-penultimate" + OTF),
                                   ("on-the-fly L4 duplication", "paper", "dup@online-penultimate")],
    },
}
for _ds in MODELS:
    for _d, _L in (("segment", "L2"), ("sequence", "L3"), ("penultimate", "L4")):
        MODELS[_ds][f"two-stage {_L}"] = [("stage one", "stage1", f"offline-{_d}-q0.50_none"),
                                         ("retrained", "grid", f"offline-{_d}-q0.50_none")]
EXPOSED = {("on-the-fly L2 settings", "on-the-fly L2 interpolation"),
           ("on-the-fly L2 settings", "on-the-fly L2 duplication"),
           ("two-stage L2", "retrained")}


def model_and_logits(ds, source, name, seed):
    if source in ("grid", "stage1"):
        run = U.find_run(ds, name, seed)
        if source == "grid":
            return run["model"], S.grid_logits(ds, name, seed)
        return run["stage1"], S.stage1_logits(ds, name, seed)
    root = S.MECH_RUNS if source == "mech" else S.PAPER_RUNS
    d = os.path.join(root, ds, name)
    z = S.run_logits(d, seed)
    res = sorted(glob.glob(os.path.join(d, f"seed{seed}", "results_*.txt")))
    stamp = re.search(r"_(\d{8}_\d{6})\.txt$", res[-1]).group(1)
    pt = glob.glob(os.path.join(d, f"seed{seed}", f"best_model_*_{stamp}_seed{seed}.pt"))
    return (pt[0] if pt else None), z


def logits_of(model, records, device):
    return L.encode(model, ECGDataset(records), device, depths=("penultimate",),
                    logits=True)["logits"]


def run(device):
    rows = []
    for ds, groups in MODELS.items():
        recs = U.load_cache(ds)["records"]
        k = U.load_cache(ds)["num_classes"]
        sup = U.supported_classes(ds)
        for seed in U.SEEDS:
            tr, _, te = U.load_split(ds, seed)
            major = int(np.bincount([int(recs[i][2]) for i in tr], minlength=k).argmax())
            keep = np.array([len(recs[i][1]) >= MIN_BEATS for i in te])
            test = [recs[i] for i in te]
            sub = [r for r, kk in zip(test, keep) if kk]
            y = np.array([int(r[2]) for r in sub])
            versions = {0: sub}
            for m in CUTS:
                versions[m] = [(b[:len(b) - m], rr[:len(rr) - m], lab) for b, rr, lab in sub]
            for group, models in groups.items():
                for label, source, name in models:
                    path, saved = model_and_logits(ds, source, name, seed)
                    if path is None:
                        print("missing model", ds, group, label, seed)
                        continue
                    model = L.load_model(path, device)
                    z = {m: logits_of(model, v, device) for m, v in versions.items()}
                    del model
                    agree = (np.nan if saved is None else
                             float((saved["test_logits"][keep].argmax(1) == z[0].argmax(1)).mean()))
                    p0 = S.softmax(z[0])
                    f0 = U.macro_f1(y, z[0].argmax(1), k, sup)
                    for m in CUTS:
                        p = S.softmax(z[m])
                        rows.append(dict(
                            dataset=ds, group=group, model=label, seed=seed, cut=m,
                            exposed=(group, label) in EXPOSED, n=len(y), saved_agree=agree,
                            d_p_major=float((p[:, major] - p0[:, major]).mean()),
                            d_pred_major=float((z[m].argmax(1) == major).mean()
                                               - (z[0].argmax(1) == major).mean()),
                            flip=float((z[m].argmax(1) != z[0].argmax(1)).mean()),
                            d_f1_sup=U.macro_f1(y, z[m].argmax(1), k, sup) - f0))
                    print(ds, seed, group, label, f"agree {agree:.4f}", flush=True)
    return pd.DataFrame(rows)


def report(df):
    pd.set_option("display.width", 250)
    cols = ["d_p_major", "d_pred_major", "flip", "d_f1_sup"]
    out = ["TR2. Removing the last m beats of real test records (records with >= 6 beats).",
           "Mean over seeds 0-4. * = trained on truncated synthetic records.",
           f"Uncut pass vs saved test logits, argmax agreement: min {df.saved_agree.min():.4f}, "
           f"median {df.saved_agree.median():.4f}", ""]
    for ds in MODELS:
        x = df[df.dataset == ds]
        for m in CUTS:
            t = (x[x.cut == m].assign(model=lambda d: np.where(d.exposed, "* ", "  ") + d.model)
                 .groupby(["group", "model"], sort=False)[cols].mean().round(4))
            out += [f"{ds}, last {m} beat(s) removed",
                    "  " + t.to_string().replace("\n", "\n  "), ""]
        out.append(f"{ds}: paired within seed, model - first model of its group "
                   "(mean ± 95% half-width)")
        for group, models in MODELS[ds].items():
            base = models[0][0]
            for label, _, _ in models[1:]:
                parts = []
                for m in CUTS:
                    a = x[(x.group == group) & (x.model == label) & (x.cut == m)].set_index("seed").sort_index()
                    b = x[(x.group == group) & (x.model == base) & (x.cut == m)].set_index("seed").sort_index()
                    if len(a) < 5 or len(b) < 5:
                        continue
                    mm, h, _ = U.paired(a.d_p_major.values, b.d_p_major.values)
                    ff, fh, _ = U.paired(a.d_f1_sup.values, b.d_f1_sup.values)
                    parts.append(f"m={m}: d_p_major {mm:+.4f}±{h:.4f}, d_f1_sup {ff:+.4f}±{fh:.4f}")
                star = "*" if (group, label) in EXPOSED else " "
                out.append(f" {star}{group} | {label} - {base}: " + " | ".join(parts))
        out.append("")
    return out


def main():
    device = L.gpu(cap_gb=20)
    os.makedirs(S.OUT, exist_ok=True)
    df = run(device)
    df.to_csv(os.path.join(S.OUT, "tr2_length_sensitivity.csv"), index=False)
    txt = "\n".join(report(df))
    with open(os.path.join(S.OUT, "tr2_length_sensitivity.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
