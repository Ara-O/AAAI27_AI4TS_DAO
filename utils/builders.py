import numpy as np
from torch.utils.data import DataLoader
from collections import Counter

from data.utils.dataset_class import ECGDataset
from data.utils.pcg_dataset import PCGDataset
from data.utils.sampler import LengthBucketBatchSampler, ClassBalancedBatchSampler
from resamplers.smote import apply_smote_depth1, _target_counts
from resamplers.raw_interp import interp_depth1_raw
from resamplers.random_oversample import oversample_depth1
from utils.splits import compute_split, load_split, split_path

import torch
import torch.nn.functional as F
import torch.nn as nn


def split_indices(args, data_list, patient_ids, seed, verbose=False):
    """Train, val and test positions of one seed, without records that have no beats.

    Only a PCG recording can have none (the segmenter found no complete beat in it); every ECG
    record has beats, so for ECG this is the split file unchanged.
    """
    labels  = np.array([record[2] for record in data_list])   # (beats, rr, label)
    groups  = np.array(patient_ids)

    if getattr(args, "split_dir", None):
        path = split_path(args.split_dir, args.dataset, seed)
        if verbose:
            print(f"Loading patient-stratified split from {path}")
        idx = load_split(path, labels, groups)
    else:
        if verbose:
            print("Patient-stratified splitting")
        idx = compute_split(labels, groups, seed)

    # rr (ECG) and bounds (PCG) both have one row per beat
    has_beats = np.array([len(record[1]) > 0 for record in data_list])
    kept = tuple(i[has_beats[i]] for i in idx)
    for name, before, after in zip(("train", "val", "test"), idx, kept):
        if len(after) < len(before):
            print(f"  {name}: left out {len(before) - len(after)} records with no complete beat")
    return kept


def build_loaders(args, data_list, seed, batch_size, num_classes, patient_ids,
                  raw_list=None):
    train_idx, val_idx, test_idx = split_indices(args, data_list, patient_ids, seed,
                                                 verbose=True)

    train_records = [data_list[i] for i in train_idx]
    val_records   = [data_list[i] for i in val_idx]
    test_records  = [data_list[i] for i in test_idx]

    print(f"  train: {len(train_records)} records")
    print(f"  val:   {len(val_records)} records")
    print(f"  test:  {len(test_records)} records")

    # Level-1 (raw-beat) oversampling, training fold only. random_oversample shares this
    # branch: it is the same level and targeting, differing only in duplicates vs blends.
    if (args.resample in ("offline_smote", "random_oversample")
            and getattr(args, "depth", "raw") == "raw"):
        raw_fill = getattr(args, "raw_fill", "smote")
        n_before = len(train_records)

        if args.resample == "random_oversample":
            # Duplicate minority records to the q-target counts; no synthesis, no kNN.
            print(f"Applying Level-1 random oversampling (q={args.smote_q})")
            train_records = oversample_depth1(
                train_records, q=args.smote_q, random_state=seed)
        elif raw_fill == "interp":
            # Blends the RAW pre-segmentation ECG and re-segments, instead of interpolating
            # the extracted beats. `raw_list` is index-aligned with `data_list`, so the train
            # fold's raw signals come from the same train_idx as its records.
            if raw_list is None:
                raise RuntimeError(
                    "--raw_fill interp needs the raw pre-segmentation signals, but "
                    "build_loaders was called without raw_list (see train.py main()).")
            print(f"Applying Level-1 raw-signal interpolation (k={args.smote_k}, "
                  f"q={args.smote_q})")
            train_records = interp_depth1_raw(
                train_records,
                [raw_list[i] for i in train_idx],
                k_neighbors=args.smote_k,
                q=args.smote_q,
                random_state=seed,
                alpha=args.smote_alpha,
            )
        else:
            print(f"Applying Level-1 SMOTE (k={args.smote_k}, q={args.smote_q})")
            train_records = apply_smote_depth1(
                train_records,
                k_neighbors=args.smote_k,
                q=args.smote_q,
                random_state=seed,
                alpha=args.smote_alpha,
            )

        n_after = len(train_records)
        print(f"[raw-oversample] Training fold: {n_before} -> {n_after} records "
              f"(+{n_after - n_before} synthetic)")

    dataset_cls = PCGDataset if args.model == "han_pcg" else ECGDataset
    if args.model == "han_pcg":
        train_ds = PCGDataset(train_records, augment=getattr(args, "augment", "none"), seed=seed)
    else:
        train_ds = dataset_cls(train_records)
    val_ds   = dataset_cls(val_records)
    test_ds  = dataset_cls(test_records)

    def make_loader(ds):
        # Every record is kept, train included: dropping each bucket's partial batch removed
        # whole short buckets for good and shrank the class counts that the L2-L4 and online
        # targets, and the latent extraction pool, are computed from.
        sampler = LengthBucketBatchSampler(
            lengths=ds.num_beats,
            batch_size=batch_size,
            drop_last=False,
        )
        return DataLoader(
            ds,
            batch_sampler=sampler,
            collate_fn=ds.collate,
            num_workers=0,
            pin_memory=True,
        )

    # Class-balanced sampling (--sampler balanced): the TRAIN loader draws records
    # class-balanced instead of bucketing by beat count. Only train is affected; val/test
    # keep the length-bucketed make_loader so evaluation sees every record exactly once.
    if getattr(args, "sampler", "length_bucket") == "balanced":
        train_loader = make_balanced_loader(train_ds, num_classes, args.smote_q, seed, batch_size)
    else:
        train_loader = make_loader(train_ds)

    return train_loader, make_loader(val_ds), make_loader(test_ds)


def make_balanced_loader(ds, num_classes, q, seed, batch_size=16):
    """Train loader drawing records class-balanced, targeting the q power law.

    Per-class draws over the epoch are exactly `_target_counts(q)` -- the same per-class
    distribution the resampling arms build by adding records, reached here by re-weighting
    which REAL records are seen. The epoch is `sum(target_c)` draws, matching the
    resampling arms' set size so a q sweep is comparable across methods.

    A flat WeightedRandomSampler is not usable: the model stacks beats within a batch, so
    every record in a batch must share a beat count. ClassBalancedBatchSampler keeps that
    invariant by allocating each class's target across beat-length buckets.
    """
    labels = np.array([int(r[2]) for r in ds.data])
    counts = np.bincount(labels, minlength=num_classes)
    present = {c: int(counts[c]) for c in range(num_classes) if counts[c] > 0}
    targets = _target_counts(present, q)

    sampler = ClassBalancedBatchSampler(
        labels=labels, lengths=ds.num_beats, targets=targets,
        batch_size=batch_size, seed=seed)
    print(f"[class-balanced-sampler] drawing {sum(targets.values())} records/epoch from "
          f"{len(labels)} real (q={q}); per-class draws "
          f"{[targets.get(c, 0) for c in range(num_classes)]}")
    return DataLoader(ds, batch_sampler=sampler,
                      collate_fn=ds.collate, num_workers=0, pin_memory=True)


# Per-dataset architecture defaults, used when --hparams isn't given (or leaves a key unset).
DATASET_HPARAM_DEFAULTS = {
    "sph": dict(conv_channels=1024, segment_hidden=1024, sequence_hidden=512,
                fc_hidden=2048, dropout=0.45),
    "cinc": dict(segment_hidden=256, sequence_hidden=256, fc_hidden=512),
    "chapman": dict(segment_hidden=256, sequence_hidden=256, fc_hidden=512),
    "reuters": dict(embed_dim=200, word_hidden=150, sent_hidden=150,
                    fc_hidden=256, dropout=0.4),
    # PCG HAN (models/han_pcg.py), the sizes it was designed with
    "circor": dict(conv_channels=128, state_hidden=128, beat_dim=256, recording_hidden=128,
                   fc_hidden=256, dropout=0.4, ratio=16),
}

# Optimizer defaults, likewise overridable via --hparams.
OPTIM_HPARAM_DEFAULTS = dict(lr=5e-4, weight_decay=3e-5)


def load_hparams(args):
    """Resolve model/optimizer hyperparameters: dataset defaults, overridden by
    --hparams JSON if given (e.g. the best_params file written by --tune)."""
    hparams = {**DATASET_HPARAM_DEFAULTS.get(args.dataset, {}), **OPTIM_HPARAM_DEFAULTS}
    if getattr(args, "hparams", None):
        import json
        with open(args.hparams) as f:
            overrides = json.load(f)
        hparams.update(overrides)
        print(f"Loaded hyperparameters from {args.hparams}: {hparams}")
    return hparams


def build_model(args, num_classes, hparams=None, vocab_size=None):
    if args.model == "han_fixed":
        from models.han_fixed import HANFixed
        if args.dataset not in DATASET_HPARAM_DEFAULTS:
            raise ValueError(f"Unknown dataset '{args.dataset}'")

        model_keys = ("conv_channels", "segment_hidden", "sequence_hidden",
                      "fc_hidden", "dropout", "kernel_size", "ratio")
        merged = {**DATASET_HPARAM_DEFAULTS[args.dataset], **(hparams or {})}
        kwargs = {k: v for k, v in merged.items() if k in model_keys}
        return HANFixed(num_classes=num_classes, **kwargs)

    if args.model == "han_pcg":
        from models.han_pcg import HANPCG
        model_keys = ("conv_channels", "state_hidden", "beat_dim", "recording_hidden",
                      "fc_hidden", "dropout", "ratio")
        merged = {**DATASET_HPARAM_DEFAULTS[args.dataset], **(hparams or {})}
        kwargs = {k: v for k, v in merged.items() if k in model_keys}
        return HANPCG(num_classes=num_classes, beat_norm=getattr(args, "beat_norm", False),
                      spectral=getattr(args, "spectral", False), **kwargs)

    raise ValueError(f"Unknown model '{args.model}'")


class FocalLoss(nn.Module):
    """Focal loss (Lin et al. 2017): down-weights easy examples via (1-p_t)^gamma."""
    def __init__(self, gamma: float = 2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight  # optional per-class alpha weights

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class LogitAdjustedLoss(nn.Module):
    """Logit-adjusted cross-entropy (Menon et al. 2021): CE on logits + tau * log(prior).

    Training against the prior-shifted logits leaves the plain logits balanced, so prediction
    uses them unchanged. tau = 1, the paper's default."""
    def __init__(self, class_counts, tau: float = 1.0):
        super().__init__()
        prior = class_counts.float().clamp(min=1)
        self.register_buffer("shift", tau * torch.log(prior / prior.sum()))

    def forward(self, logits, targets):
        return F.cross_entropy(logits + self.shift, targets)


def build_criterion(balance: str, class_counts: torch.Tensor, num_classes: int, device):
    if balance == "none":
        return nn.CrossEntropyLoss()

    if balance == "weighted":
        freq = class_counts.float().clamp(min=1)
        w = (1.0 / freq)
        w = w / w.sum() * num_classes
        return nn.CrossEntropyLoss(weight=w.to(device))

    if balance == "focal":
        return FocalLoss(gamma=2.0).to(device)

    if balance == "class_balanced":
        # Cui et al. (2019) "Class-Balanced Loss Based on Effective Number of Samples"
        n = class_counts.float().numpy()
        N = n.sum()
        beta = (N - 1.0) / N
        effective_num = (1.0 - beta ** n) / (1.0 - beta)
        w = torch.tensor(1.0 / effective_num, dtype=torch.float32)
        w = w / w.sum() * num_classes
        return nn.CrossEntropyLoss(weight=w.to(device))

    if balance == "logit_adjusted":
        return LogitAdjustedLoss(class_counts).to(device)

    raise ValueError(f"Unknown balance method: {balance}")