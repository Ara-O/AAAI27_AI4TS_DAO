# analysis/paper

The paper's comparisons, the training runs they add, and the LaTeX tables. Run from the repo
root after the grid and `analysis/mechanisms/`. Every script writes only to `out/` (and the
queues to `runs/`).

## Training runs (train.py unchanged)

| Script | Runs |
|---|---|
| `run_queue.py` | R1: every interpolation arm rerun as duplication (`--smote_alpha 0.001`), same settings and flags (SPH L1, on-the-fly L2, L4; Chapman L1, on-the-fly L2, L3, L4). R2: Chapman cross-entropy on RR × 30. R3: SPH class-balanced sampling on RR × 30. A3: CirCor stage-one models scored on test (no gradient step) |
| `r8_queue.py` | R8: SPH on-the-fly L3 as duplication, the eighth R1 comparison |

```bash
python analysis/paper/run_queue.py --make_cache   # Chapman RR x 30 cache, once
python analysis/paper/run_queue.py
python analysis/paper/r8_queue.py
```

Both queues run on two local GPUs, each job under a memory cap (`scripts/capped.py`); per-GPU
limits are read from `slots.txt` in this folder if it exists (defaults in the scripts).

## Analyses and tables

| Table (LaTeX label) | Script | Output |
|---|---|---|
| Main results, q = 0.50 (`tab:main`) | `paper_tables.py`, from `analysis/mechanisms/out/metrics.csv` and saved logits | |
| Off-class rates (`tab:offclass`) | `analysis/mechanisms/p3_purity.py` | `p3_summary.csv` |
| Interpolation vs duplication (`tab:dup`) | `r1_synthesis_vs_duplication.py` (R1, R8) | `out/r1_synthesis_vs_duplication.csv` |
| Two-stage vs its stage-one model (`tab:stageone`) | `a1_decision_shift.py` (A1) | `out/a1_decision_shift.csv` |
| Depth on a shared encoder (`tab:shared`) | `a2_common_encoder.py` (A2; from T1, T2) | `out/a2_common_encoder.csv` |
| RR probes (`tab:probes`) | `analysis/mechanisms/p1_probes.py`, `s1_stage_one.py` | `p1_probes.csv`, `s1_stage_one.csv` |
| RR input scaling (`tab:rr`) | `r23_rr.py` (R2, R3), `analysis/mechanisms/x3_rr_after_rebalancing.py` | `out/r23_rr.csv`, `x3_rr_after_rebalancing.csv` |
| Classes, q sensitivity (`tab:classes`, `tab:q`) | `paper_tables.py`, from `metrics.csv` | |
| CirCor (`tab:circor`) | `a3_circor_stage_one.py` (A3) | `out/a3_circor_stage_one.csv` |
| Beat truncation (`tab:trunc`, `tab:lengthcue`) | `tr1_truncation_amount.py` (TR1), `tr2_length_sensitivity.py` (TR2) | `out/tr1_*.csv`, `out/tr2_*.csv` |
| Overfitting checks (text) | `o1_overfitting.py` (O1) | `out/o1_overfitting.csv` |

```bash
python analysis/paper/a1_decision_shift.py
python analysis/paper/a2_common_encoder.py
python analysis/paper/a3_circor_stage_one.py
python analysis/paper/r1_synthesis_vs_duplication.py
python analysis/paper/r23_rr.py                 # --no_probe skips the L3 RR probes (GPU)
python analysis/paper/o1_overfitting.py
python analysis/paper/tr1_truncation_amount.py  # --verify checks the L1 rebuild against smote_depth1
python analysis/paper/tr2_length_sensitivity.py # GPU
python analysis/paper/paper_tables.py           # -> out/paper_tables.tex (needs \usepackage{booktabs})
```

Conventions in the tables: means over seeds 0-4; scores as mean ± SD; differences paired within
seed as mean ± 95% half-width (t, 4 df), with † when the interval excludes zero. WR =
well-represented classes (at least 10 test records in every seed).
