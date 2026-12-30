"""The paper's result tables, as LaTeX (no training, no GPU).

Every number is read from the saved outputs below or recomputed from saved logits, so the
tables can be regenerated after any change:

  Table 1  main results, q = 0.50         mechanisms/out/metrics.csv (grid, from logits); CE + LA
                                          and CE on RR x 30 from logits
  Table 2  off-class rates                mechanisms/out/p3_summary.csv (kNN vote, k = 10, full space)
  Table 3  interpolation vs duplication   paper/out/r1_synthesis_vs_duplication.csv
  Table 4  two-stage vs its stage one     paper/out/a1_decision_shift.csv (Part A)
  Table 5  depth on a shared encoder      paper/out/a2_common_encoder.csv
  Table 6  RR probes                      mechanisms/out/p1_probes.csv, metrics.csv, s1_stage_one.csv
  Table 7  RR input scaling               logits of the RR runs; R^2 from mechanisms/out/x3_*.csv,
                                          p1_probes.csv and paper/out/r23_rr.csv
  Appendix classes, q sensitivity, CirCor (a3_circor_stage_one.csv), beat truncation (tr1, tr2)

Conventions: means over seeds 0-4. "a +- b" in a cell is mean +- SD over seeds for scores, and
mean +- 95% half-width (paired within seed, t with 4 df) for differences; a dagger marks a
difference whose interval excludes zero. WR = well-represented classes (>= 10 test records in
every seed). Needs \\usepackage{booktabs}.

  python analysis/paper/paper_tables.py
Writes out/paper_tables.tex.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

import paper_utils as S
from paper_utils import U

OUTM = os.path.join(S.REPO, "analysis", "mechanisms", "out")
OTF = "-q0.50-a1-k5-cap4-pc1_none"
TIMING = {"sph": ["C", "D", "E"], "chapman": ["AFIB"]}
DSNAME = {"sph": "SPH", "chapman": "Chapman"}


# ---------------------------------------------------------------- formatting

def f3(x, digits=3):
    """Scores and differences drop the leading zero (.627); percentages (1 digit) keep it."""
    s = f"{abs(x):.{digits}f}"
    s = s[1:] if s.startswith("0") and digits >= 2 else s
    return ("-" if x < 0 and float(s) != 0 else "") + s


def ms(v, bold=False):
    v = np.asarray(v, float)
    core = f"{f3(v.mean())}_{{\\pm {f3(v.std(ddof=1))}}}"
    return f"$\\mathbf{{{core}}}$" if bold else f"${core}$"


def mean_only(v, digits=3):
    return f"${f3(np.mean(v), digits)}$"


def dci(m, h, digits=3, scale=1.0):
    m, h = m * scale, h * scale
    sign = "-" if m < 0 and round(abs(m), digits) > 0 else "+"
    dag = "^{\\dagger}" if abs(m) > h else ""
    return f"${sign}{f3(abs(m), digits)} \\pm {f3(h, digits)}{dag}$"


def cap1(s):
    return s[:1].upper() + s[1:]


def paired(a, b):
    m, h, _ = U.paired(np.asarray(a, float), np.asarray(b, float))
    return m, h


def table(label, caption, colspec, header, body, wide=False, size="\\small", tabcolsep=None):
    env = "table*" if wide else "table"
    out = [f"\\begin{{{env}}}[t]", "\\centering", size]
    if tabcolsep:
        out.append(f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}")
    out += [f"\\caption{{{caption}}}", f"\\label{{{label}}}",
            f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"] + header + ["\\midrule"]
    out += body + ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}", ""]
    return "\n".join(out)


def row(cells):
    return " & ".join(cells) + " \\\\"


# ---------------------------------------------------------------- data access

METRICS = pd.read_csv(os.path.join(OUTM, "metrics.csv"))


def grid(ds, arm, col):
    x = METRICS[(METRICS.dataset == ds) & (METRICS.arm == arm)].sort_values("seed")
    assert len(x) == 5, (ds, arm, len(x))
    return x[col].to_numpy(float)


def scores_from_logits(ds, z_by_seed, adjust=False):
    """{f1, f1_sup, f1_<cls>} per seed from saved logits (optionally after validation-tuned LA)."""
    k = U.load_cache(ds)["num_classes"]
    names = U.class_names(ds)
    sup = U.supported_classes(ds)
    recs = U.load_cache(ds)["records"]
    out = {"f1": [], "f1_sup": [], **{f"f1_{c}": [] for c in names}}
    for seed, z in z_by_seed.items():
        logits = z["test_logits"]
        if adjust:
            tr, _, _ = U.load_split(ds, seed)
            counts = np.bincount([int(recs[i][2]) for i in tr], minlength=k).astype(float)
            logits, _ = S.logit_adjust(z["val_logits"], z["val_y"], logits, counts, k)
        pred = logits.argmax(1)
        y = z["test_y"]
        out["f1"].append(U.macro_f1(y, pred, k))
        out["f1_sup"].append(U.macro_f1(y, pred, k, sup))
        f = U.per_class_prf(y, pred, k)[2]
        for i, c in enumerate(names):
            out[f"f1_{c}"].append(f[i])
    return {kk: np.array(v) for kk, v in out.items()}


def run_dir_logits(root, ds, name):
    return {s: S.run_logits(os.path.join(root, ds, name), s) for s in U.SEEDS}


def grid_scores(ds, arm):
    return {"f1": grid(ds, arm, "test_f1"), "f1_sup": grid(ds, arm, "test_f1_sup"),
            **{f"f1_{c}": grid(ds, arm, f"test_f1_{c}") for c in U.class_names(ds)}}


# ---------------------------------------------------------------- Table 1

def table_main():
    groups = [
        ("Baseline", [("CE", "none_none")]),
        ("Loss reweighting", [("Inverse-frequency weighting", "none_weighted"),
                              ("Class-balanced loss", "none_class_balanced"),
                              ("Focal loss", "none_focal")]),
        ("Resampling, no synthesis", [("Duplication, $L_1$", "random-raw-q0.50_none"),
                                      ("Duplication, two-stage $L_4$", "random-penultimate-q0.50_none"),
                                      ("CBS", "none-cbs-q0.50_none")]),
        ("Post-hoc correction", [("cRT", "crt-penultimate_none"), ("LA on CE", "LA")]),
        ("Interpolation", [("$L_1$ (strategies coincide)", "offline-raw-q0.50_none"),
                           ("Two-stage $L_2$", "offline-segment-q0.50_none"),
                           ("Two-stage $L_3$", "offline-sequence-q0.50_none"),
                           ("Two-stage $L_4$", "offline-penultimate-q0.50_none"),
                           ("On-the-fly $L_2$", "online-segment" + OTF),
                           ("On-the-fly $L_3$", "online-sequence" + OTF),
                           ("On-the-fly $L_4$", "online-penultimate" + OTF)]),
        ("No oversampling", [("CE, RR input $\\times 30$", "RR30")]),
    ]
    cols = {"sph": ["f1", "f1_sup"] + [f"f1_{c}" for c in TIMING["sph"]],
            "chapman": ["f1", "f1_sup"] + [f"f1_{c}" for c in TIMING["chapman"]]}
    vals = {}
    for ds in ("sph", "chapman"):
        for _, rows in groups:
            for label, arm in rows:
                if arm == "LA":
                    v = scores_from_logits(ds, {s: S.grid_logits(ds, "none_none", s) for s in U.SEEDS},
                                           adjust=True)
                elif arm == "RR30":
                    root = S.MECH_RUNS if ds == "sph" else S.PAPER_RUNS
                    v = scores_from_logits(ds, run_dir_logits(root, ds, "ce@ce-arm-rr-x30"))
                else:
                    v = grid_scores(ds, arm)
                vals[(ds, arm)] = v
    # sanity: the logits path reproduces metrics.csv for plain CE
    chk = scores_from_logits("sph", {s: S.grid_logits("sph", "none_none", s) for s in U.SEEDS})
    assert np.allclose(chk["f1_sup"], grid("sph", "none_none", "test_f1_sup"))
    best = {}
    for ds in cols:
        for c in cols[ds]:
            best[(ds, c)] = max((np.mean(vals[(ds, a)][c]), a) for _, rows in groups for _, a in rows)[1]
    body = []
    for gi, (gname, rows) in enumerate(groups):
        if gi:
            body.append("\\addlinespace")
        body.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{gname}}}}} \\\\")
        for label, arm in rows:
            cells = ["\\quad " + label]
            for ds in ("sph", "chapman"):
                for c in cols[ds]:
                    cells.append(ms(vals[(ds, arm)][c], bold=best[(ds, c)] == arm))
            body.append(row(cells))
    header = ["& \\multicolumn{5}{c}{SPH} & \\multicolumn{3}{c}{Chapman} \\\\",
              "\\cmidrule(lr){2-6} \\cmidrule(lr){7-9}",
              row(["Method", "All", "WR", "C", "D", "E", "All", "WR", "AFIB"])]
    cap = ("Test macro-F1 over all classes (All) and over the well-represented classes (WR), and "
           "F1 of the timing-defined classes, at $q = 0.50$; mean $\\pm$ SD over five seeds. Each "
           "configuration uses its own tuned hyperparameters, except CE with the RR input "
           "$\\times 30$, which reuses the CE hyperparameters without retuning. Bold: highest mean "
           "per column. Seed-to-seed spread is comparable to many of the differences, so paired "
           "comparisons are in Tables~\\ref{tab:dup}--\\ref{tab:rr}.")
    return table("tab:main", cap, "l" + "c" * 8, header, body, wide=True, tabcolsep="4pt")


# ---------------------------------------------------------------- Table 2

def table_offclass():
    p = pd.read_csv(os.path.join(OUTM, "p3_summary.csv"))
    p = p[(p.definition == "knn_full") & (p.k == 10)]
    body = []
    for i, ds in enumerate(("sph", "chapman")):
        if i:
            body.append("\\addlinespace")
        body.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{DSNAME[ds]}}}}} \\\\")
        for d in ("L2", "L3", "L4"):
            fz = p[(p.dataset == ds) & (p.depth == d) & (p.encoder == "frozen")].iloc[0]
            of = p[(p.dataset == ds) & (p.depth == d) & (p.encoder == "otf")].iloc[0]
            body.append(row([f"\\quad $L_{d[1]}$",
                             f"${100 * fz.synth:.1f}$", f"${100 * fz.real:.1f}$",
                             dci(fz.excess, fz.ci, digits=1, scale=100),
                             dci(of.excess, of.ci, digits=1, scale=100)]))
    header = ["& \\multicolumn{3}{c}{Two-stage (frozen encoder)} & On-the-fly \\\\",
              "\\cmidrule(lr){2-4} \\cmidrule(lr){5-5}",
              row(["Depth", "Synth.", "Real", "Excess", "Excess"])]
    cap = ("Off-class rate (\\%): the share of points whose ten nearest real training records "
           "vote for another class (parents excluded for synthetic points, the record itself for "
           "real ones). Real rates are weighted to the synthetic points' class mix. Excess = "
           "synthetic $-$ real, in percentage points, mean $\\pm$ 95\\% half-width over five "
           "seeds; $^{\\dagger}$: interval excludes zero. Synthesis at $L_1$ is not covered by "
           "this measure. On-the-fly: the same measure in the final on-the-fly model's encoder.")
    return table("tab:offclass", cap, "lcccc", header, body, tabcolsep="3pt")


# ---------------------------------------------------------------- Table 3

def table_dup():
    r = pd.read_csv(os.path.join(S.OUT, "r1_synthesis_vs_duplication.csv"))
    comps = [("sph", "offline-raw", "$L_1$"), ("sph", "online-segment", "On-the-fly $L_2$"),
             ("sph", "online-sequence", "On-the-fly $L_3$"),           # R8
             ("sph", "online-penultimate", "On-the-fly $L_4$"),
             ("chapman", "offline-raw", "$L_1$"), ("chapman", "online-segment", "On-the-fly $L_2$"),
             ("chapman", "online-sequence", "On-the-fly $L_3$"),
             ("chapman", "online-penultimate", "On-the-fly $L_4$")]
    body, per = [], []
    last = None
    for ds, st, label in comps:
        if ds != last:
            if last:
                body.append("\\addlinespace")
            body.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{DSNAME[ds]}}}}} \\\\")
            last = ds
        x = r[(r.dataset == ds) & (r.settings == st)]
        v = {m: x[x.model == m].sort_values("seed").f1_sup.to_numpy() for m in
             ("cross-entropy", "duplication", "interpolation")}
        mi, hi = paired(v["interpolation"], v["duplication"])
        d = v["interpolation"] - v["duplication"]
        per.append((d.mean(), d.std(ddof=1) / np.sqrt(len(d))))
        if len(v["cross-entropy"]):
            md, hd = paired(v["duplication"], v["cross-entropy"])
            ce, dce = ms(v["cross-entropy"]), dci(md, hd)
        else:                                  # SPH on-the-fly L3: no CE run at its settings
            ce, dce = "--", "--"
        body.append(row(["\\quad " + label, ce, ms(v["duplication"]),
                         ms(v["interpolation"]), dci(mi, hi), dce]))
    n = len(per)
    pooled = np.mean([m for m, _ in per])
    se = np.sqrt(sum(s ** 2 for _, s in per)) / n
    h = stats.t.ppf(0.975, 4 * n) * se
    # matches r1_synthesis_vs_duplication.txt (-0.0021 over the first 7 comparisons; -0.0068 with R8)
    assert n == 8 and abs(pooled - (-0.0068)) < 5e-4, (n, pooled)
    body += ["\\midrule",
             row([f"Pooled ({n} comparisons)", "", "", "", dci(pooled, h), ""])]
    header = [row(["Configuration", "CE", "Duplication", "Interpolation",
                   "Interp.\\ $-$ dup.", "Dup.\\ $-$ CE"])]
    cap = ("Interpolation against duplication under identical hyperparameters, parents and "
           "training steps (duplication: $\\lambda \\sim \\mathrm{Beta}(0.001, 0.001)$); CE "
           "uses the same hyperparameters. WR macro-F1, mean $\\pm$ SD; differences paired within "
           "seed, mean $\\pm$ 95\\% half-width; $^{\\dagger}$: interval excludes zero. The pooled "
           f"interval uses $\\mathrm{{SE}} = \\sqrt{{\\sum_i \\mathrm{{SE}}_i^2}}/{n}$ and a $t$ quantile "
           f"with {4 * n} degrees of freedom. SPH on-the-fly $L_3$ has its own hyperparameters, "
           "so it has no CE run at equal settings (--).")
    return table("tab:dup", cap, "lccccc", header, body, wide=True)


# ---------------------------------------------------------------- Table 4

def table_stageone():
    a = pd.read_csv(os.path.join(S.OUT, "a1_decision_shift.csv"))
    a = a[a.part == "A"]
    body = []
    for i, ds in enumerate(("sph", "chapman")):
        if i:
            body.append("\\addlinespace")
        body.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{DSNAME[ds]}}}}} \\\\")
        for comp, label in (("L2", "Two-stage $L_2$"), ("L3", "Two-stage $L_3$"),
                            ("L4", "Two-stage $L_4$"), ("L4-cRT", "cRT")):
            x = a[(a.dataset == ds) & (a.comparison == comp)]
            g = {m: x[x.model == m].sort_values("seed") for m in
                 ("stage one", "stage one + LA", "retrained")}
            f = {m: g[m].f1_sup.to_numpy() for m in g}
            auc = {m: g[m].auc_sup.to_numpy() for m in g}
            body.append(row(["\\quad " + label, ms(f["stage one"]), ms(f["stage one + LA"]),
                             ms(f["retrained"]), dci(*paired(f["retrained"], f["stage one + LA"])),
                             ms(auc["stage one"]), ms(auc["retrained"]),
                             dci(*paired(auc["retrained"], auc["stage one"]))]))
    header = ["& \\multicolumn{4}{c}{WR macro-F1} & \\multicolumn{3}{c}{WR AUC} \\\\",
              "\\cmidrule(lr){2-5} \\cmidrule(lr){6-8}",
              row(["Configuration", "Stage one", "+ LA", "Retrained", "Retr.\\ $-$ (+ LA)",
                   "Stage one", "Retrained", "Retr.\\ $-$ stage one"])]
    cap = ("Each two-stage model against the stage-one model it starts from, as trained and after "
           "post-hoc logit adjustment (LA, $\\tau$ selected on validation). Retrained: the "
           "oversampled two-stage model (interpolation at $q = 0.50$), or for cRT the "
           "class-balanced classifier. Scores mean $\\pm$ SD; differences paired within seed, "
           "mean $\\pm$ 95\\% half-width; $^{\\dagger}$: interval excludes zero.")
    return table("tab:stageone", cap, "lccccccc", header, body, wide=True)


# ---------------------------------------------------------------- Table 5

def table_shared():
    a = pd.read_csv(os.path.join(S.OUT, "a2_common_encoder.csv"))
    cols = [("own encoder (grid)", "smote", "reinit"),
            ("shared encoder (L4 arm stage one)", "none", "reinit"),
            ("shared encoder (L4 arm stage one)", "ros", "reinit"),
            ("shared encoder (L4 arm stage one)", "smote", "reinit"),
            ("shared encoder (L4 arm stage one)", "none", "warm")]

    def get(ds, col, depth):
        view, fill, init = col
        x = a[(a.dataset == ds) & (a.view == view) & (a.fill == fill) & (a.init == init)
              & (a.depth == depth)].sort_values("seed")
        assert len(x) == 5, (ds, col, depth)
        return x.f1_sup.to_numpy()

    body, enc = [], {}
    for i, ds in enumerate(("sph", "chapman")):
        if i:
            body.append("\\addlinespace")
        body.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{DSNAME[ds]}}}}} \\\\")
        for d in ("L2", "L3", "L4"):
            body.append(row([f"\\quad $L_{d[1]}$"] + [mean_only(get(ds, c, d)) for c in cols]))
        for d in ("L2", "L3"):
            body.append(row([f"\\quad $L_{d[1]} - L_4$"] +
                            [dci(*paired(get(ds, c, d), get(ds, c, "L4"))) for c in cols]))
        x = a[(a.dataset == ds) & (a.view == cols[1][0])]
        enc[ds] = x.groupby("seed").enc_f1_sup.first().mean()
    header = ["& Own encoder & \\multicolumn{3}{c}{Shared encoder, re-initialized} & Shared, warm \\\\",
              "\\cmidrule(lr){2-2} \\cmidrule(lr){3-5} \\cmidrule(lr){6-6}",
              row(["Depth", "Interpolation", "None", "Duplication", "Interpolation", "None"])]
    cap = ("WR macro-F1 of the layers above each depth, retrained on a frozen encoder. Own encoder: "
           "the two-stage configuration of Table~\\ref{tab:main}, each depth on its own stage-one "
           "model. Shared encoder: one stage-one model per seed (that of the $L_4$ configuration; "
           f"WR macro-F1 {f3(enc['sph'])} on SPH, {f3(enc['chapman'])} on Chapman) for every "
           "depth, with the layers above re-initialized or warm-started from stage one, and "
           "retrained with no oversampling, duplication or interpolation. Means over five seeds; "
           "depth differences paired within seed, mean $\\pm$ 95\\% half-width; $^{\\dagger}$: "
           "interval excludes zero.")
    return table("tab:shared", cap, "lccccc", header, body, wide=True)


# ---------------------------------------------------------------- Table 6

def table_probes():
    p = pd.read_csv(os.path.join(OUTM, "p1_probes.csv"))
    s1 = pd.read_csv(os.path.join(OUTM, "s1_stage_one.csv"))
    s1 = s1[(s1.part == "test") & np.isclose(pd.to_numeric(s1.q, errors="coerce"), 0.5)]
    tcls = {"sph": "D", "chapman": "AFIB"}
    encs = [("CE", "CE arm", "-", ("grid", "none_none")),
            ("Stage one, $L_2$", "stage one", "L2", ("s1", "L2")),
            ("Stage one, $L_3$", "stage one", "L3", ("s1", "L3")),
            ("Stage one, $L_4$", "stage one", "L4", ("s1", "L4")),
            ("On-the-fly $L_2$", "on-the-fly final", "L2", ("grid", "online-segment" + OTF)),
            ("On-the-fly $L_3$", "on-the-fly final", "L3", ("grid", "online-sequence" + OTF)),
            ("On-the-fly $L_4$", "on-the-fly final", "L4", ("grid", "online-penultimate" + OTF))]
    body = []
    for label, kind, armd, (src, key) in encs:
        cells = [label]
        for ds in ("sph", "chapman"):
            x = p[(p.dataset == ds) & (p.kind == kind) & (p.arm_depth == armd)]
            l2 = x[x.level == "L2"].sort_values("seed")
            l3 = x[x.level == "L3"].sort_values("seed")
            assert len(l2) == 5 and len(l3) == 5, (ds, label)
            if src == "grid":
                tf = grid(ds, key, f"test_f1_{tcls[ds]}")
            else:
                y = s1[(s1.dataset == ds) & (s1.depth == key)].sort_values("seed")
                assert len(y) == 5
                tf = y[f"s1_f1_{tcls[ds]}"].to_numpy()
            cells += [mean_only(l3.own_f1_sup_test), mean_only(tf), mean_only(l2.r2_rr_cv),
                      mean_only(l3.r2_rr_cv), mean_only(l3.r2_rr_mean)]
        body.append(row(cells))
        if label in ("CE", "Stage one, $L_4$"):
            body.append("\\addlinespace")
    sub = ["WR", "Timing", "Var.\\ $L_2$", "Var.\\ $L_3$", "Mean $L_3$"]
    header = ["& \\multicolumn{5}{c}{SPH (timing class D)} & \\multicolumn{5}{c}{Chapman (timing class AFIB)} \\\\",
              "\\cmidrule(lr){2-6} \\cmidrule(lr){7-11}",
              "& \\multicolumn{2}{c}{Model F1} & \\multicolumn{3}{c}{Probe $R^2$} "
              "& \\multicolumn{2}{c}{Model F1} & \\multicolumn{3}{c}{Probe $R^2$} \\\\",
              "\\cmidrule(lr){2-3} \\cmidrule(lr){4-6} \\cmidrule(lr){7-8} \\cmidrule(lr){9-11}",
              row(["Encoder"] + sub + sub)]
    cap = ("Linear probes of inter-beat timing. Probe $R^2$: held-out $R^2$ of a linear regression "
           "from the representation to each record's RR variability (Var., SD / mean of its RR "
           "intervals) or mean RR interval (Mean); at $L_2$ a record is summarized by the mean and "
           "spread of its beat embeddings, and $L_3$ is the record embedding. Model F1: the "
           "encoder's own test WR macro-F1 and F1 of the timing class (SPH D: premature "
           "complexes). Stage one, $L_d$: the stage-one model of the two-stage $L_d$ configuration. Means over "
           "five seeds.")
    return table("tab:probes", cap, "l" + "c" * 10, header, body, wide=True, tabcolsep="4pt")


# ---------------------------------------------------------------- Table 7

def table_rr():
    x3 = pd.read_csv(os.path.join(OUTM, "x3_rr_after_rebalancing.csv"))
    p1 = pd.read_csv(os.path.join(OUTM, "p1_probes.csv"))
    r23 = pd.read_csv(os.path.join(S.OUT, "r23_rr.csv"))

    def x3cv(run):
        v = x3[x3.run == run].r2_rr_cv
        assert len(v) == 5, run
        return v.to_numpy()

    def p1cv(ds, kind, armd):
        v = p1[(p1.dataset == ds) & (p1.kind == kind) & (p1.arm_depth == armd) & (p1.level == "L3")]
        assert len(v) == 5
        return v.r2_rr_cv.to_numpy()

    def r23cv(item, ds, settings, scale):
        v = r23[(r23.item == item) & (r23.dataset == ds) & (r23.settings == settings)
                & (r23.rr_scale == scale)].r2_rr_cv
        assert len(v) == 5
        return v.to_numpy()

    def logits_of(src, ds, name):
        if src == "grid":
            return {s: S.grid_logits(ds, name, s) for s in U.SEEDS}
        if src == "stage1":
            return {s: S.stage1_logits(ds, name, s) for s in U.SEEDS}
        root = S.MECH_RUNS if src == "mech" else S.PAPER_RUNS
        return run_dir_logits(root, ds, name)

    # best oversampling configuration at q = 0.50, by mean WR macro-F1
    def best_os(ds):
        arms = [a for a in METRICS[METRICS.dataset == ds].arm.unique()
                if a.split("-")[0] in ("offline", "online", "random") and "q0.50" in a]
        return max(arms, key=lambda a: grid(ds, a, "test_f1_sup").mean())

    sph_best, ch_best = best_os("sph"), best_os("chapman")
    pretty = {"online-segment" + OTF: "on-the-fly $L_2$", "online-penultimate" + OTF: "on-the-fly $L_4$",
              "online-sequence" + OTF: "on-the-fly $L_3$", "offline-raw-q0.50_none": "interpolation $L_1$",
              "random-penultimate-q0.50_none": "duplication, two-stage $L_4$",
              "random-raw-q0.50_none": "duplication $L_1$"}
    blocks = {
        "sph": [
            ("CE, CE hyperparameters", [
                ("RR $\\times1$", ("grid", "none_none"), x3cv("CE arm (grid)"), None),
                ("RR $\\times10$", ("mech", "ce@ce-arm-rr-x10"), None, 0),
                ("RR $\\times30$", ("mech", "ce@ce-arm-rr-x30"), x3cv("ce@ce-arm-rr-x30"), 0)]),
            ("CE, $L_3$-configuration hyperparameters", [
                ("RR $\\times1$", ("stage1", "offline-sequence-q0.50_none"), p1cv("sph", "stage one", "L3"), None),
                ("RR $\\times10$", ("mech", "ce@L3-arm-rr-x10"), None, 0),
                ("RR $\\times30$", ("mech", "ce@L3-arm-rr-x30"), x3cv("ce@L3-arm-rr-x30"), 0)]),
            ("CBS, CE hyperparameters", [
                ("RR $\\times1$", ("mech", "cbs@ce"), x3cv("cbs@ce"), None),
                ("RR $\\times30$", ("paper", "cbs@ce-arm-rr-x30"), r23cv("R3", "sph", "CBS, RR x 30", 30), 0)]),
            ("Best oversampling, RR $\\times 1$", [
                (cap1(pretty.get(sph_best, sph_best)), ("grid", sph_best), x3cv("on-the-fly L2 (grid)") if sph_best == "online-segment" + OTF
                 else None, None)]),
        ],
        "chapman": [
            ("CE, CE hyperparameters", [
                ("RR $\\times1$", ("grid", "none_none"), r23cv("R2", "chapman", "CE-arm settings", 1), None),
                ("RR $\\times30$", ("paper", "ce@ce-arm-rr-x30"), r23cv("R2", "chapman", "CE-arm settings", 30), 0)]),
            ("CE, $L_4$-configuration hyperparameters", [
                ("RR $\\times1$", ("stage1", "offline-penultimate-q0.50_none"), r23cv("R2", "chapman", "L4-arm settings", 1), None),
                ("RR $\\times30$", ("paper", "ce@L4-arm-rr-x30"), r23cv("R2", "chapman", "L4-arm settings", 30), 0)]),
            ("Best oversampling, RR $\\times 1$", [
                (cap1(pretty.get(ch_best, ch_best)), ("grid", ch_best), p1cv("chapman", "on-the-fly final", "L4")
                 if ch_best == "online-penultimate" + OTF else None, None)]),
        ],
    }
    tcls = {"sph": "D", "chapman": "AFIB"}
    body = []
    for i, ds in enumerate(("sph", "chapman")):
        if i:
            body.append("\\addlinespace")
        body.append(f"\\multicolumn{{7}}{{l}}{{\\textbf{{{DSNAME[ds]}}} (timing class: {tcls[ds]})}} \\\\")
        kept = {}
        for gname, rows in blocks[ds]:
            base = None
            body.append(f"\\multicolumn{{7}}{{l}}{{\\quad \\textit{{{gname}}}}} \\\\")
            for j, (label, (src, name), cv, _) in enumerate(rows):
                sc = scores_from_logits(ds, logits_of(src, ds, name))
                kept[(src, name)] = sc
                if j == 0:
                    base = sc
                d = "" if j == 0 or base is None else dci(*paired(sc["f1_sup"], base["f1_sup"]))
                dt = "" if j == 0 else dci(*paired(sc[f"f1_{tcls[ds]}"], base[f"f1_{tcls[ds]}"]))
                lab = f"\\qquad {label}"
                body.append(row([lab, ms(sc["f1_sup"]), d, ms(sc["f1"]),
                                 ms(sc[f"f1_{tcls[ds]}"]), dt,
                                 mean_only(cv) if cv is not None else "--"]))
        # CE on RR x 30 (CE hyperparameters) against the best oversampling configuration, same splits
        rr = kept[("mech" if ds == "sph" else "paper", "ce@ce-arm-rr-x30")]
        bo = kept[("grid", sph_best if ds == "sph" else ch_best)]
        body.append(row(["\\qquad CE, RR $\\times 30$ $-$ best", "",
                         dci(*paired(rr["f1_sup"], bo["f1_sup"])), "", "",
                         dci(*paired(rr[f"f1_{tcls[ds]}"], bo[f"f1_{tcls[ds]}"])), ""]))
    header = [row(["", "WR F1", "$\\Delta$ WR vs.\\ $\\times 1$", "All F1", "Timing F1",
                   "$\\Delta$ timing vs.\\ $\\times 1$", "$R^2$ RR var.\\ ($L_3$)"])]
    cap = ("Scaling the RR input by a constant factor in every split, with no oversampling. Each "
           "block reuses one existing set of hyperparameters without retuning; $\\times 1$ is the "
           "existing model with those hyperparameters. Scores mean $\\pm$ SD; $\\Delta$ paired "
           "within seed against $\\times 1$ of the same block, mean $\\pm$ 95\\% half-width; "
           "$^{\\dagger}$: interval excludes zero. $R^2$: the $L_3$ RR-variability probe of "
           "Table~\\ref{tab:probes} (not run at $\\times 10$ or for the duplication model). Best "
           "oversampling: the interpolation or duplication configuration with the highest mean WR "
           "macro-F1 at $q = 0.50$ in Table~\\ref{tab:main}; the last row of each block is paired "
           "within seed on the same splits (the two use different hyperparameters).")
    return table("tab:rr", cap, "lcccccc", header, body, wide=True)


# ---------------------------------------------------------------- appendix

SPH_DESC = {
    "A": "Normal EKG", "C": "Sinus tachycardia, bradycardia or arrhythmia",
    "D": "Atrial or junctional premature complexes; junctional escape",
    "E": "Atrial fibrillation, atrial flutter, junctional tachycardia",
    "F": "Ventricular premature complexes", "H": "AV conduction (PR interval, AV block)",
    "I": "Intraventricular conduction (fascicular, bundle-branch block; preexcitation)",
    "J": "Axis deviation, low voltage", "K": "Chamber enlargement, hypertrophy",
    "L": "ST segment, T wave, QT interval", "M": "Myocardial infarction"}
CH_DESC = {"AFIB": "Atrial fibrillation", "AFL": "Atrial flutter", "AT": "Atrial tachycardia",
           "SB": "Sinus bradycardia", "SR": "Sinus rhythm", "STach": "Sinus tachycardia",
           "SVT": "Supraventricular tachycardia"}


def table_classes():
    body = []
    for i, ds in enumerate(("sph", "chapman")):
        recs = U.load_cache(ds)["records"]
        names = U.class_names(ds)
        y = np.array([int(r[2]) for r in recs])
        n = np.bincount(y, minlength=len(names))
        mins = np.min([np.bincount(y[U.load_split(ds, s)[2]], minlength=len(names))
                       for s in U.SEEDS], axis=0)
        sup = set(U.supported_classes(ds))
        desc = SPH_DESC if ds == "sph" else CH_DESC
        if i:
            body.append("\\addlinespace")
        body.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{DSNAME[ds]}}}: {len(recs):,} records, "
                    f"{len(names)} classes}} \\\\")
        for c in np.argsort(-n):
            nm = names[c]
            body.append(row([f"\\quad {nm}", desc[nm], f"{n[c]:,}", f"{mins[c]:,}",
                             ("WR" if c in sup else "") + (", timing" if nm in TIMING[ds] else "")]))
    header = [row(["Class", "Diagnostic statements", "Records", "Min.\\ test", "Role"])]
    cap = ("Classes after keeping single-category records. Min.\\ test: fewest test records over "
           "the five seeds. WR: well-represented (at least ten test records in every seed). "
           "Timing: classes defined mainly by beat timing.")
    return table("tab:classes", cap, "llrrl", header, body, wide=True)


def table_q():
    arms = [("$L_1$", "offline-raw-q{q}_none"), ("Two-stage $L_2$", "offline-segment-q{q}_none"),
            ("Two-stage $L_3$", "offline-sequence-q{q}_none"),
            ("Two-stage $L_4$", "offline-penultimate-q{q}_none"),
            ("On-the-fly $L_2$", "online-segment-q{q}-a1-k5-cap4-pc1_none"),
            ("On-the-fly $L_3$", "online-sequence-q{q}-a1-k5-cap4-pc1_none"),
            ("On-the-fly $L_4$", "online-penultimate-q{q}-a1-k5-cap4-pc1_none")]
    qs = ("0.70", "0.50", "0.35")
    body = []
    for label, pat in arms:
        cells = ["\\quad " + label]
        for ds in ("sph", "chapman"):
            for q in qs:
                cells.append(ms(grid(ds, pat.format(q=q), "test_f1_sup")))
        body.append(row(cells))
    ce = {ds: grid(ds, "none_none", "test_f1_sup") for ds in ("sph", "chapman")}
    header = ["& \\multicolumn{3}{c}{SPH} & \\multicolumn{3}{c}{Chapman} \\\\",
              "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
              row(["Interpolation", "$q{=}0.70$", "$0.50$", "$0.35$", "$0.70$", "$0.50$", "$0.35$"])]
    cap = ("WR macro-F1 by oversampling strength $q$ ($q = 1$: no oversampling; smaller $q$: "
           "stronger rebalancing); mean $\\pm$ SD over five seeds, each configuration with its own "
           f"tuned hyperparameters. CE without oversampling: {ms(ce['sph'])} on SPH, "
           f"{ms(ce['chapman'])} on Chapman.")
    return table("tab:q", cap, "lcccccc", header, body, wide=True, tabcolsep="4pt")


def table_circor():
    a = pd.read_csv(os.path.join(S.OUT, "a3_circor_stage_one.csv"))
    body = []
    for d in ("state", "beat", "recording", "penultimate"):
        x = a[a.depth == d]
        g = {m: x[x.model == m].sort_values("seed") for m in ("stage one", "stage one + LA", "retrained")}
        pf = {m: g[m].present_f1.to_numpy() for m in g}
        au = {m: g[m].auc.to_numpy() for m in g}
        body.append(row([f"\\quad {d.capitalize()}", ms(pf["stage one"]), ms(pf["stage one + LA"]),
                         ms(pf["retrained"]), dci(*paired(pf["retrained"], pf["stage one"])),
                         dci(*paired(au["retrained"], au["stage one"]))]))
    header = [row(["Depth", "Stage one", "+ LA", "Retrained", "Retr.\\ $-$ stage one",
                   "$\\Delta$ AUC"])]
    cap = ("CirCor DigiScope phonocardiograms (murmur Present vs.\\ Absent, recording level): "
           "two-stage interpolation at $q = 0.50$ at each depth of a hierarchical PCG model "
           "against its own stage-one model. Present-class F1 mean $\\pm$ SD; differences paired "
           "within seed, mean $\\pm$ 95\\% half-width; $^{\\dagger}$: interval excludes zero.")
    return table("tab:circor", cap, "lccccc", header, body, wide=True)


def table_trunc():
    t1 = pd.read_csv(os.path.join(S.OUT, "tr1_truncation_amount.csv"))
    t2 = pd.read_csv(os.path.join(S.OUT, "tr2_length_sensitivity.csv"))
    arms = ["L1 interpolation", "L1 duplication", "two-stage L2 interpolation",
            "on-the-fly L2 interpolation", "on-the-fly L2 duplication"]
    lab = {"L1 interpolation": "$L_1$ interpolation", "L1 duplication": "$L_1$ duplication",
           "two-stage L2 interpolation": "Two-stage $L_2$ interpolation",
           "on-the-fly L2 interpolation": "On-the-fly $L_2$ interpolation",
           "on-the-fly L2 duplication": "On-the-fly $L_2$ duplication"}

    def pooled(ds, arm, col):
        x = t1[(t1.dataset == ds) & (t1.arm == arm)]
        return x.groupby("seed").apply(lambda g: np.average(g[col], weights=g.n_syn_per_epoch),
                                       include_groups=False).mean()

    body1 = [row(["\\quad " + lab[a]] + [c for ds in ("sph", "chapman") for c in
                                         (f"${100 * pooled(ds, a, 'shorter_share'):.0f}$",
                                          f"${pooled(ds, a, 'lost_mean'):.1f}$",
                                          f"${f3(pooled(ds, a, 'len_auc'), 2)}$")]) for a in arms]
    header1 = ["& \\multicolumn{3}{c}{SPH} & \\multicolumn{3}{c}{Chapman} \\\\",
               "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
               row(["Arm", "Cut (\\%)", "Beats lost", "Length AUC"] * 1 + ["Cut (\\%)", "Beats lost",
                                                                         "Length AUC"])]
    cap_amount = ("Beat truncation at $L_1$ and $L_2$ ($q = 0.50$): share of synthetic records with "
            "fewer beats than the parent $\\lambda$ leans to (for duplication, the copied record), "
            "mean beats removed, and the probability that a synthetic record has fewer beats than "
            "a real record of its class (0.5: same length distribution). All oversampled classes, "
            "weighted by synthetic count; means over five seeds. $L_3$ and $L_4$ never truncate.")
    pairs = [("on-the-fly L2 settings", "on-the-fly L2 interpolation", "CE", "On-the-fly $L_2$ interp.\\ $-$ CE", True),
             ("on-the-fly L2 settings", "on-the-fly L2 duplication", "CE", "On-the-fly $L_2$ dup.\\ $-$ CE", True),
             ("two-stage L2", "retrained", "stage one", "Two-stage $L_2$ $-$ stage one", True),
             ("on-the-fly L4 settings", "on-the-fly L4 interpolation", "CE", "On-the-fly $L_4$ interp.\\ $-$ CE", False),
             ("on-the-fly L4 settings", "on-the-fly L4 duplication", "CE", "On-the-fly $L_4$ dup.\\ $-$ CE", False),
             ("two-stage L3", "retrained", "stage one", "Two-stage $L_3$ $-$ stage one", False),
             ("two-stage L4", "retrained", "stage one", "Two-stage $L_4$ $-$ stage one", False)]
    body2 = ["\\multicolumn{5}{l}{\\textit{Trained on truncated synthetic records}} \\\\"]
    for gi, (grp, mdl, base, label, exposed) in enumerate(pairs):
        if gi == 3:
            body2 += ["\\addlinespace",
                      "\\multicolumn{5}{l}{\\textit{Rebalanced, never truncated (controls)}} \\\\"]
        cells = ["\\quad " + label]
        for ds in ("sph", "chapman"):
            for m in (1, 3):
                a = t2[(t2.dataset == ds) & (t2.group == grp) & (t2.model == mdl) & (t2.cut == m)].sort_values("seed")
                b = t2[(t2.dataset == ds) & (t2.group == grp) & (t2.model == base) & (t2.cut == m)].sort_values("seed")
                cells.append(dci(*paired(a.d_p_major, b.d_p_major)))
        body2.append(row(cells))
    header2 = ["& \\multicolumn{2}{c}{SPH} & \\multicolumn{2}{c}{Chapman} \\\\",
               "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
               row(["Model $-$ control", "1 beat", "3 beats", "1 beat", "3 beats"])]
    cap_cue = ("Learned length cue: change in the majority class's predicted probability (SPH: A; "
            "Chapman: SB) when the last 1 or 3 beats of real test records are removed, relative "
            "to a control with the same hyperparameters (records with $\\geq 6$ beats). Paired "
            "within seed, mean $\\pm$ 95\\% half-width; $^{\\dagger}$: interval excludes zero. "
            "$L_1$ models were not saved.")
    return (table("tab:trunc", cap_amount, "lcccccc", header1, body1, wide=True)
            + table("tab:lengthcue", cap_cue, "lcccc", header2, body2, wide=True))


def main():
    parts = ["% Generated by analysis/paper/paper_tables.py -- do not edit by hand; rerun the script.",
             "% Needs \\usepackage{booktabs}.", "",
             "% ===== Main paper =====", table_main(), table_offclass(), table_dup(),
             table_stageone(), table_shared(), table_probes(), table_rr(),
             "% ===== Appendix =====", table_classes(), table_q(), table_circor(), table_trunc()]
    path = os.path.join(S.OUT, "paper_tables.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print("wrote", path)


if __name__ == "__main__":
    main()
