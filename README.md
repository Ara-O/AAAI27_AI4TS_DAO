# Revisiting Depth-Aware Oversampling in Hierarchical EKG Models: The Role of Inter-Beat Timing

Code for the submission. A hierarchical attention network (HAN) for 12-lead EKG is trained with
minority-class oversampling at four depths of its hierarchy, integrated in two ways (two-stage
retraining above a frozen encoder, or on-the-fly synthesis every batch), against loss-reweighting,
resampling and post-hoc baselines. CirCor (heart-sound PCG) is used as a third dataset.

| Depth | `--depth` | What a sample is | Two-stage (`offline_smote`) | On-the-fly (`online_smote`) |
|---|---|---|---|---|
| L1 | `raw` | beats `(S, 300, 12)` | synthesize records before training | — |
| L2 | `segment` | beat embeddings `(S, D)` | freeze encoder, oversample, retrain sequence LSTM + head | synthesize every batch |
| L3 | `sequence` | record vector `(D,)` | retrain fc + classifier | synthesize every batch |
| L4 | `penultimate` | fc features `(D,)` | retrain classifier | synthesize every batch |

Every arm oversamples to the same per-class target, `round(majority^(1-q) · n^q)`, for
q ∈ {0.70, 0.50, 0.35}. `--smote_alpha 0.001` turns interpolation into duplication
(λ ~ Beta(0.001, 0.001)) with the same pairs and the same training steps.

## Layout

```
train.py                      training, tuning (Optuna) and evaluation entry point
models/                       han_fixed.py (EKG HAN and its depth taps), han_pcg.py (PCG HAN)
resamplers/                   L1 SMOTE, latent SMOTE (two-stage), on-the-fly oversampler, random oversampling
data/, utils/                 loaders, samplers, preprocessing, split handling
splits/                       patient-disjoint folds: seeds 0-4 for evaluation, seed 50 for tuning
tools/                        build_cache.py (preprocess once), make_splits.py, circor_segmenter.py
third_party/                  parallel_hsmm_murmur (CirCor beat segmenter), unmodified, with its licence
scripts/                      SLURM pipeline (submit.sh and the jobs it queues), local runners
analysis/posthoc_adjustment/  post-hoc logit adjustment and tau-normalisation baselines
analysis/mechanisms/          probes, stage-one scoring, head refits and the settings-vs-method runs
analysis/paper/               the paper's comparisons, their training queues, and paper_tables.py
results/grid/hparams/         tuned settings of every arm (SPH, Chapman)
results/circor/hparams/       tuned settings of every CirCor arm
```

## Setup

Python 3.12 and the packages in `requirements.txt` (PyTorch with CUDA for training).
Run everything from the repository root.

Data (not included; place each folder next to this repository, or pass `--data_path`):

- **SPH** (Shandong Provincial Hospital 12-lead database): `../sph/` with `metadata.csv`,
  `code.csv` and `records/*.h5`.
- **Chapman-Shaoxing**, as distributed with the PhysioNet/CinC Challenge 2021 training data:
  `../chapman/` with the `JS*.hea` / `JS*.mat` WFDB records.
- **CirCor DigiScope** v1.0.3 (PhysioNet): `../circor/` with `training_data/` and
  `training_data.csv`.

## Reproducing the results

1. **Preprocess** each dataset once (the split files are already in `splits/`):
   ```bash
   python tools/build_cache.py --dataset sph --data_path ../sph --out results/grid/cache/sph.pkl
   python tools/build_cache.py --dataset chapman --data_path ../chapman --out results/grid/cache/chapman.pkl
   ```
2. **Grid (SPH, Chapman).** `scripts/submit.sh` queues every job on a SLURM cluster with its
   dependencies: cache, one Optuna search per method and depth (30 trials on the seed-50 split
   at q = 0.50), seeds 0-4 of every arm at every q, cRT on banked L4 encoders, and the post-hoc
   baselines. Set the paths in `scripts/common.sh` first. Tuned settings are included in
   `results/grid/hparams/`, so the searches finish at once; delete them to tune again.
   `scripts/run_local.py` runs the same jobs on one machine.
   ```bash
   bash scripts/submit.sh            # both datasets; --cancel cancels the queue
   ```
   A single run, for reference:
   ```bash
   python train.py --model han_fixed --dataset sph --data_path ../sph \
       --data_cache results/grid/cache/sph.pkl --split_dir splits \
       --resample online_smote --depth penultimate --balance none --smote_q 0.50 \
       --hparams results/grid/hparams/sph/online-penultimate.json --seeds 0,1,2,3,4 \
       --output_dir results/grid/sph/online-penultimate-q0.50-a1-k5-cap4-pc1_none
   ```
3. **CirCor.** Train the per-seed beat segmenter, build the cache from its segmentations, then run
   the grid (tuned settings in `results/circor/hparams/`) and summarise it:
   ```bash
   python tools/circor_segmenter.py --data_path ../circor --out_dir results/grid/segmentation/circor --seeds 0 1 2 3 4 50
   python tools/build_cache.py --dataset circor --data_path ../circor \
       --segmentation results/grid/segmentation/circor --out results/circor/circor_all.pkl
   python scripts/circor_grid.py
   python scripts/circor_summary.py
   ```
4. **Additional runs and analyses**: `analysis/mechanisms/README.md`, then
   `analysis/paper/README.md`, which also maps every table of the paper to its script.

## Result files included

The per-seed results behind every table, so each number can be checked without retraining:
`analysis/mechanisms/out/*.csv`, `analysis/paper/out/*.csv`, `results/circor/{summary,per_seed}.csv`,
and the generated tables, `analysis/paper/out/paper_tables.tex`. Rebuilding the tables with
`analysis/paper/paper_tables.py` also needs the data caches and the saved logits of the runs.
