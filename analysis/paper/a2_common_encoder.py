"""A2. Depth under two-stage integration, on each arm's own encoder against one shared encoder.
No training: collates the grid (results/grid/) and the mechanism analyses T1 (layers
above L3 / L4 refitted) and T2 (layers above L2 retrained) on the same banked encoder, the L4
arm's stage-one model (plain cross-entropy), per seed.

T1 and T2 used one retrain recipe per dataset and depth, chosen on the tuning seed (50), for
every encoder and fill. "reinit" re-initialises the
layers above the depth, as the grid's two-stage arms do; T2's reinit budget of 5k steps is
about what the grid's L2 arm got.

  python analysis/paper/a2_common_encoder.py
Writes out/a2_common_encoder.csv and out/a2_common_encoder.txt.
"""
import os

import numpy as np
import pandas as pd

import paper_utils as S
from paper_utils import U

MO = os.path.join(U.REPO, "analysis", "mechanisms", "out")
GRID = {"L2": "offline-segment-q0.50_none", "L3": "offline-sequence-q0.50_none",
        "L4": "offline-penultimate-q0.50_none"}


def main():
    m = pd.read_csv(os.path.join(MO, "metrics.csv"))
    s1 = pd.read_csv(os.path.join(MO, "s1_stage_one.csv"))
    t1 = pd.read_csv(os.path.join(MO, "t1_head_refits.csv"))
    t2 = pd.read_csv(os.path.join(MO, "t2_l2_retrain.csv"))
    rows = []
    for ds in U.DATASETS:
        for depth, tag in GRID.items():
            g = m[(m.dataset == ds) & (m.arm == tag)].sort_values("seed")
            st = s1[(s1.dataset == ds) & (s1.depth == depth) & (s1.part == "test")
                    & (pd.to_numeric(s1.q, errors="coerce") == 0.5)].sort_values("seed")
            for seed in U.SEEDS:
                gr, sr = g[g.seed == seed].iloc[0], st[st.seed == seed].iloc[0]
                rows.append(dict(dataset=ds, view="own encoder (grid)", depth=depth, fill="smote",
                                 init="reinit", seed=seed, f1=gr.test_f1, f1_sup=gr.test_f1_sup,
                                 enc_f1=sr.s1_f1, enc_f1_sup=sr.s1_f1_sup))
        x = t1[(t1.dataset == ds) & (t1.encoder == "l4_s1")]
        for r in x.itertuples():
            rows.append(dict(dataset=ds, view="shared encoder (L4 arm stage one)", depth=r.depth,
                             fill=r.fill, init=r.init, seed=r.seed, f1=r.f1, f1_sup=r.f1_sup,
                             enc_f1=r.own_f1, enc_f1_sup=r.own_f1_sup))
        x = t2[(t2.dataset == ds) & (t2.encoder == "l4_s1") & (t2.budget.isin(["reinit-5k", "warm-5k"]))]
        for r in x.itertuples():
            rows.append(dict(dataset=ds, view="shared encoder (L4 arm stage one)", depth="L2",
                             fill=r.fill, init=r.budget.split("-")[0], seed=r.seed, f1=r.f1,
                             f1_sup=r.f1_sup, enc_f1=r.own_f1, enc_f1_sup=r.own_f1_sup))
    df = pd.DataFrame(rows)
    df["d_sup"] = df.f1_sup - df.enc_f1_sup
    df["d_all"] = df.f1 - df.enc_f1
    df.to_csv(os.path.join(S.OUT, "a2_common_encoder.csv"), index=False)

    def ci(v):
        mm, h = U.mean_ci(v)
        return f"{mm:+.3f}±{h:.3f}"

    lines = ["A2. Two-stage by depth: each arm on its own encoder (grid, q = 0.50, interpolation) "
             "against one shared encoder (L4 arm's stage one). f1 = all classes, f1_sup = supported; "
             "d_ = paired difference from the encoder's own (stage-one) score, 95% half-width."]
    for ds in U.DATASETS:
        d = df[df.dataset == ds]
        lines.append(f"\n{ds}")
        for (view, init, fill), g in d.groupby(["view", "init", "fill"], sort=False):
            for depth in ("L2", "L3", "L4"):
                h = g[g.depth == depth].sort_values("seed")
                if h.empty:
                    continue
                lines.append(f"  {view:34s} {init:6s} {fill:5s} {depth}: f1 {h.f1.mean():.3f}  "
                             f"f1_sup {h.f1_sup.mean():.3f}  encoder f1_sup {h.enc_f1_sup.mean():.3f}  "
                             f"d_sup {ci(h.d_sup.values)}  d_all {ci(h.d_all.values)}")
        # depth contrasts on the shared encoder, reinit, interpolation and none
        sh = d[(d.view.str.startswith("shared")) & (d.init == "reinit")]
        for fill in ("none", "smote"):
            p = sh[sh.fill == fill].pivot_table(index="seed", columns="depth", values="f1_sup")
            for a, b in (("L3", "L4"), ("L2", "L4"), ("L2", "L3")):
                mm, h, _ = U.paired(p[a].values, p[b].values)
                lines.append(f"  shared encoder, reinit, {fill:5s}: {a} - {b} supported {mm:+.3f}±{h:.3f}")
        own = d[d.view.str.startswith("own")].pivot_table(index="seed", columns="depth", values="f1_sup")
        enc = d[d.view.str.startswith("own")].pivot_table(index="seed", columns="depth", values="enc_f1_sup")
        for a, b in (("L3", "L4"), ("L2", "L4")):
            mm, h, _ = U.paired(own[a].values, own[b].values)
            me, he, _ = U.paired(enc[a].values, enc[b].values)
            lines.append(f"  own encoders: {a} - {b} supported {mm:+.3f}±{h:.3f}; "
                         f"their stage-one models {me:+.3f}±{he:.3f}")
    txt = "\n".join(lines)
    with open(os.path.join(S.OUT, "a2_common_encoder.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
