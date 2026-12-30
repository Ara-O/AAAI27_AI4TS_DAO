# analysis/mechanisms

Analyses of the finished grid runs (`results/grid/`) and the extra training runs they need. Each
script reads saved models, logits or logs, writes only to `out/`, and is run from the repo root.

| Script | Code | What it does | Writes |
|---|---|---|---|
| `mech_utils.py`, `levels.py`, `synth_sets.py` | | Shared helpers: run loading, metrics, the representation at each depth and the forward pass from it, synthetic-sample sets | |
| `inventory.py` | | Test and validation metrics of every grid run, recomputed from its saved logits | `out/metrics.csv` |
| `curves.py` | | Training curves parsed from the job logs | `out/curves.csv` |
| `s1_stage_one.py` | S1, S2 | Scores every banked stage-one model of the two-stage arms | `out/stage1_logits/`, `out/s1_stage_one.csv` |
| `p1_probes.py` | P1, P2 | Linear and ridge probes of the frozen representations (rhythm classes, mean RR, RR variability) | `out/p1_probes.csv` |
| `p3_purity.py` | P3 | Off-class rate of synthetic samples (kNN vote) at L2-L4 | `out/p3_purity.csv`, `out/p3_summary.csv` |
| `run_training.py` | T3, X2 | Training queue: cross-entropy and class-balanced sampling with other arms' settings (T3); cross-entropy on RR × 10 / × 30 caches (X2) | `runs/` |
| `t3_settings_vs_method.py` | T3, X2 | Method against cross-entropy at equal settings; RR rescaling | `out/t3_settings_vs_method.csv` |
| `x3_rr_after_rebalancing.py` | X3 | What rebalancing adds once RR is scaled (SPH) | `out/x3_rr_after_rebalancing.csv` |
| `t1_head_refits.py` | T1 | Refits the layers above L3 / L4 on fixed encoders with three fills | `out/t1_head_refits.csv` |
| `t2_l2_retrain.py` | T2 | Retrains everything above L2 on fixed encoders | `out/t2_l2_retrain.csv` |
| `test_levels.py` | | Checks the level interface against the saved logits of every model | `out/test_levels_*.csv` |

Order: the grid first; then `inventory.py` and `s1_stage_one.py`; then `run_training.py
--make_caches` and `run_training.py`; then the rest in any order.

```bash
python analysis/mechanisms/inventory.py
python analysis/mechanisms/s1_stage_one.py
python analysis/mechanisms/run_training.py --make_caches
python analysis/mechanisms/run_training.py
python analysis/mechanisms/t3_settings_vs_method.py
python analysis/mechanisms/x3_rr_after_rebalancing.py
python analysis/mechanisms/p1_probes.py
python analysis/mechanisms/p3_purity.py
python analysis/mechanisms/t1_head_refits.py
python analysis/mechanisms/t2_l2_retrain.py
```

The GPU analyses use GPU 1 under a memory cap (`levels.gpu()`); set `CUDA_VISIBLE_DEVICES` to
change it.
