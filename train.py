import os

import argparse
import copy
import json
import sys

sys.path.append("../")

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, precision_score, recall_score, roc_auc_score,
                             f1_score, precision_recall_fscore_support)
from tqdm import tqdm
import numpy as np
from datetime import datetime

from data.datasets.sph import load_sph_dataset
from data.datasets.cinc2020 import load_cinc_dataset
from data.datasets.chapman import load_chapman_dataset
from data.utils.r_peak_processing import extract_all_beats
from utils.set_seed import set_seed
from utils.builders import (build_loaders, build_model, build_criterion, load_hparams,
                            split_indices)
from utils.utils import format_per_class_table, get_class_counts

# Latent taps per model, shallow -> deep. The ECG HAN's "segment" and the PCG HAN's "state" and
# "beat" are per-beat sequences (one record = a variable-length run of vectors); the rest are one
# vector per record.
ECG_DEPTHS = ("segment", "sequence", "penultimate")
PCG_DEPTHS = ("state", "beat", "recording", "penultimate")
PER_BEAT_DEPTHS = ("segment", "state", "beat")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, required=True,
                   choices=["sph", "cinc", "chapman", "circor"])
    p.add_argument("--model", type=str, required=True, choices=["han_fixed", "han_pcg"],
                   help="han_fixed: the ECG HAN. han_pcg: the PCG HAN (audio -> states -> beats "
                        "-> recording), for --dataset circor.")
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--smote_q", type=float, default=0.5,
               help="Power-law resampling exponent: target = majority^(1-q) * n^q. "
                    "q=1 no resampling, q=0 full balance, q=0.5 square-root sampling. "
                    "Post-resample imbalance is (original imbalance)^q.")
    p.add_argument("--output_dir", type=str, default="results")
    p.add_argument("--resample", type=str, default="none",
                   choices=["none", "offline_smote", "random_oversample", "online_smote"],
                   help="none | offline_smote (two-stage: pre-train, extract and synthesize, retrain) | "
                        "random_oversample (two-stage, same depths as offline_smote, but "
                        "DUPLICATES minority records to the q-target counts instead of "
                        "interpolating them) | "
                        "online_smote (on-the-fly: extract minority simples during batch processing)")
    p.add_argument("--depth", type=str, default="raw",
                   choices=["raw", "segment", "sequence", "penultimate", "state", "beat", "recording"],
                   help="Where to resample: raw (Level-1 beats) | segment (Level-2 per-beat "
                        "embeddings) | sequence (Level-3 record vector) | penultimate (Level-4 fc features). "
                        "The PCG HAN's taps are state (per-beat S1/systole/S2/diastole embeddings) | "
                        "beat (per-beat embeddings) | recording (record vector) | penultimate.")
    p.add_argument("--retrain_epochs", type=int, default=20,
                   help="Stage-2 retraining epochs for the offline smote")
    p.add_argument("--smote_k", type=int, default=5, help="SMOTE nearest-neighbour count")
    p.add_argument("--smote_encode_batch", type=int, default=256,
                   help="Online SMOTE only: max records per encoder forward pass when "
                        "rebuilding the per-epoch k-NN index. That index encodes a "
                        "class's whole record pool (not a training-sized batch), so a "
                        "class with many same-length records can otherwise be pushed "
                        "through the encoder in one huge pass and OOM. Lower this if you "
                        "still see CUDA OOM during start_epoch/_build_index.")
    p.add_argument("--smote_alpha", type=float, default=1.0,
                   help="Beta(alpha, alpha) shape for the SMOTE/mixup interpolation "
                        "weight (replaces uniform rng.random()). alpha<1 is U-shaped "
                        "(near-duplicates of one parent), alpha=1 recovers the old "
                        "uniform behaviour, alpha>1 concentrates mass near 0.5 "
                        "(heavier blending). Applies to offline and online SMOTE alike.")
    p.add_argument("--balance", type=str, default="none",
                   choices=["none", "weighted", "focal", "class_balanced", "logit_adjusted"],
                   help="Class imbalance handling: none | weighted (class-weighted CE) | "
                        "focal (focal loss) | class_balanced (Cui et al. effective number) | "
                        "logit_adjusted (Menon et al. logit-adjusted CE, tau = 1)")
    p.add_argument("--raw_fill", type=str, default="smote",
                   choices=["smote", "interp"],
                   help="How the Level-1 raw arm fills the class deficit. "
                        "smote: recordwise SMOTE over the extracted beat tensors (default). "
                        "interp: blend the RAW pre-segmentation ECGs of two records and "
                        "re-segment the blend, so the synthetic record's beats and RR come "
                        "from R-peak detection on the blended waveform rather than being "
                        "averaged from its parents. The naive-interpolation baseline for L1.")
    p.add_argument("--latent_fill", type=str, default="smote",
                   choices=["smote", "cb_sampler"],
                   help="How the Level-4 retrain fills the class deficit. "
                        "smote: interpolate new penultimate features (default). "
                        "cb_sampler: literal cRT (Kang et al.) -- no synthesis at all; the "
                        "REAL features are drawn with a class-balanced WeightedRandomSampler. "
                        "Full balance by construction, so --smote_q does not apply.")
    p.add_argument("--sampler", type=str, default="length_bucket",
                   choices=["length_bucket", "balanced"],
                   help="How the training fold is batched. "
                        "length_bucket: group records by beat count (default, padding-efficient). "
                        "balanced: draw records class-balanced with a WeightedRandomSampler, "
                        "targeting the same q power law as the resampling arms, so the expected "
                        "per-class draws equal _target_counts(q). No synthesis; the epoch is "
                        "sum(target) draws. Requires --resample none. Loses beat-length "
                        "bucketing (mixed-length batches pad more).")
    p.add_argument("--hparams", type=str, default=None,
                   help="Path to a JSON file of model/optimizer hyperparameters")
    p.add_argument("--save_stage1", type=str, default=None,
                   help="Directory to bank each seed's stage-1 (pre-retrain) encoder in. "
                        "Nothing about the two-stage latent arms changes stage 1, so the "
                        "banked weights can be replayed by --stage1_ckpt to hold the "
                        "encoder fixed across arms.")
    p.add_argument("--stage1_ckpt", type=str, default=None,
                   help="Reuse banked stage-1 weights instead of training them: a "
                        "--save_stage1 directory, or an explicit path containing '{seed}'. "
                        "The seed loop then loads the encoder and goes straight to the "
                        "stage-2 retrain, so two arms can be compared on identical frozen "
                        "representations.")
    p.add_argument("--keep_ckpt", action="store_true",
                   help="Keep each seed's best_model_*.pt in --output_dir instead of deleting "
                        "it after testing, so the trained model can be analysed afterwards.")
    p.add_argument("--dump_latents", type=str, default=None,
                   help="Directory to write each seed's stage-1 representations in. One "
                        "pickle per seed holds the train and validation folds at all three "
                        "latent depths, so the geometry the offline arms interpolate in can "
                        "be measured offline. Stage 1 is identical across arms, so any run "
                        "produces it -- plain '--resample none' is the cheapest.")
    p.add_argument("--seeds", type=str, default="0,1,2,3,4",
                   help="Comma-separated seeds to run, so seeds of one arm can run as separate jobs.")
    p.add_argument("--split_dir", type=str, default=None,
                   help="Load each seed's fold indices from this directory (written by "
                        "tools/make_splits.py) instead of regenerating them.")
    p.add_argument("--save_logits", type=str, default=None,
                   help="Directory to write each seed's final-model validation and test logits "
                        "in, with the natural training-fold class counts. Needs --split_dir, so "
                        "the saved rows map back to records.")
    p.add_argument("--save_synth", type=str, default=None,
                   help="Directory to write each seed's synthetic-sample parents in: one row per "
                        "synthetic sample (class, both parents as record ids, lambda, and for "
                        "on-the-fly the epoch), so the samples can be rebuilt from a saved "
                        "encoder. Needs --split_dir.")
    # PCG training recipe (han_pcg only; the defaults are the original recipe)
    p.add_argument("--beat_norm", action="store_true",
                   help="han_pcg: end the beat MLP with LayerNorm instead of ReLU.")
    p.add_argument("--spectral", action="store_true",
                   help="han_pcg: add a log-spectrogram branch to the conv front end.")
    p.add_argument("--warmup_epochs", type=float, default=0.0,
                   help="Ramp the learning rate up linearly over this many epochs of steps.")
    p.add_argument("--augment", type=str, default="none", choices=["none", "crop", "crop_noise"],
                   help="han_pcg training batches only: crop = a random run of consecutive "
                        "beats per record (at least half of them); crop_noise also adds a "
                        "random gain and white noise at 25-45 dB SNR.")
    p.add_argument("--snapshot_epochs", type=str, default=None,
                   help="Comma-separated epochs after which to save the model to "
                        "<output_dir>/snapshots/, e.g. 1,5,10,15,20,25.")
    p.add_argument("--data_cache", type=str, default=None,
                   help="Pickle of the preprocessed dataset, written by "
                        "tools/build_cache.py. Skips denoising and beat extraction.")
    p.add_argument("--tune_dir", type=str, default="tune",
                   help="Directory for the per-trial tuning log (--tune only)")
    p.add_argument("--hparams_dir", type=str, default="hparams",
                   help="Directory for the tuned best_params file (--tune only)")
    p.add_argument("--hparams_out", type=str, default=None,
                   help="Also write the tuned best_params to this exact path (--tune only), so "
                        "a follow-up job can pass the same path to --hparams without looking "
                        "up the timestamped file.")
    p.add_argument("--tune_storage", type=str, default=None,
                   help="SQLite file to keep the Optuna study in (--tune only). Rerunning the "
                        "same command resumes the study instead of starting over.")
    p.add_argument("--tune_seed", type=int, default=50,
                   help="Seed of the split and RNG used for tuning (--tune only). Kept apart "
                        "from the evaluation seeds so no evaluation seed is the tuning seed.")
    p.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter search instead of training")
    p.add_argument("--n_trials", type=int, default=30, help="Number of Optuna trials (--tune only)")
    p.add_argument("--tune_epochs", type=int, default=25, help="Epochs per trial during tuning")

    args = p.parse_args()
    if args.resample == "online_smote" and args.depth == "raw":
        p.error("--resample online_smote needs a latent depth "
                "(--depth segment | sequence | penultimate); 'raw' is offline-only")
    # cb_sampler replaces the synthesis step of the offline Level-4 retrain, so it is
    # meaningless anywhere else. Erroring beats silently running plain SMOTE.
    if args.latent_fill != "smote" and not (args.resample == "offline_smote"
                                            and args.depth == "penultimate"):
        p.error(f"--latent_fill {args.latent_fill} needs "
                "--resample offline_smote --depth penultimate "
                f"(got --resample {args.resample} --depth {args.depth})")
    # Raw-signal interpolation replaces the synthesis step of the Level-1 raw arm, and only
    # that arm has pre-segmentation signals to blend. Erroring beats silently running plain
    # beat-tensor SMOTE.
    if args.raw_fill != "smote" and not (args.resample == "offline_smote"
                                         and args.depth == "raw"):
        p.error(f"--raw_fill {args.raw_fill} needs --resample offline_smote --depth raw "
                f"(got --resample {args.resample} --depth {args.depth})")
    if args.save_logits and not args.split_dir:
        p.error("--save_logits needs --split_dir: logit rows are stored in split-file order")
    if args.save_synth and not args.split_dir:
        p.error("--save_synth needs --split_dir: parents are mapped to records through it")
    if (args.dataset == "circor") != (args.model == "han_pcg"):
        p.error("--dataset circor goes with --model han_pcg, and han_pcg only with circor")
    if args.dataset == "circor":
        # The beats come from a segmenter trained per split seed, which only the cache holds.
        if not (args.data_cache and args.split_dir):
            p.error("--dataset circor needs --data_cache (built from the segmentation, "
                    "tools/build_cache.py) and --split_dir")
        # Interpolating raw audio is not defined: two recordings differ in length, beat count
        # and rate, and blending two oscillating signals cancels them rather than giving a
        # heart sound in between. Random duplication at the raw level is fine.
        if args.resample in ("offline_smote", "online_smote") and args.depth == "raw":
            p.error("--dataset circor has no raw-level SMOTE (interpolating audio is not "
                    "defined); use a latent --depth, or --resample random_oversample --depth raw")
    model_depths = PCG_DEPTHS if args.model == "han_pcg" else ECG_DEPTHS
    if args.depth != "raw" and args.depth not in model_depths:
        p.error(f"--model {args.model} has the latent depths {', '.join(model_depths)} "
                f"(got --depth {args.depth})")
    if args.data_cache and args.raw_fill != "smote":
        p.error("--data_cache holds extracted beats only; --raw_fill interp needs the raw signals")
    # Class-balanced sampling is a standalone baseline: over a two-stage latent arm it would
    # make extract_latents iterate a *resampled* train loader, extracting duplicated latents
    # before SMOTE, which silently contaminates the arm. Erroring beats that.
    if args.sampler != "length_bucket" and args.resample != "none":
        p.error(f"--sampler {args.sampler} needs --resample none (got --resample "
                f"{args.resample}); the two-stage latent arms extract their representations "
                "from the train loader, so a resampled loader would leak into extraction")
    return args


def resample_tag(args):
    tag = _base_resample_tag(args)
    # The class-balanced sampler is orthogonal to the resampling arm, so when it is active
    # it forks the filename on its own -- the same arm with and without it must not collide.
    # q drives its targeting, so it belongs in the tag.
    if getattr(args, "sampler", "length_bucket") == "balanced":
        tag = f"{tag}-cbs-q{args.smote_q:.2f}"
    return tag


def _base_resample_tag(args):
    if args.resample == "offline_smote":
        # The raw-signal-interpolation baseline is a different synthesis rule at the same
        # level and q, so it must not share a filename with offline-raw. (The shell HPPAT
        # globs match exact substrings, so "offline-raw-q0.50" cannot pick up this tag.)
        if getattr(args, "raw_fill", "smote") == "interp":
            return f"naive-interp-raw-q{args.smote_q:.2f}"
        # cb_sampler is full-balance by construction, so q has no effect on it -- leaving
        # q in the tag would give three identical runs three different filenames.
        if args.latent_fill == "cb_sampler":
            return f"crt-{args.depth}"
        return f"offline-{args.depth}-q{args.smote_q:.2f}"
    if args.resample == "random_oversample":
        # Duplication, not interpolation -- must not share a filename with offline-{depth}.
        return f"random-{args.depth}-q{args.smote_q:.2f}"
    if args.resample == "online_smote":
        # Everything that changes what the online arm actually does goes in the tag,
        # so two configs never share a results filename. CAP / PARENT_CAP are module
        # constants (not CLI), pulled here so editing them still forks the filename.
        from resamplers.online_smote import CAP, PARENT_CAP
        return (f"online-{args.depth}-q{args.smote_q:.2f}-a{args.smote_alpha:g}"
                f"-k{args.smote_k}-cap{CAP:g}-pc{PARENT_CAP:g}")
    return args.resample


# --- stage-1 encoder bank -------------------------------------------------------------
#
# Nothing about a two-stage latent arm touches stage 1: --depth, --latent_fill and
# --smote_q all act after the freeze point, and build_loaders only resamples at
# --depth raw. So one banked encoder per seed can be replayed by every latent arm,
# which is the only way to compare fills on *identical* frozen representations
# (and it skips the expensive half of the run).

# Keys that determine the stage-1 weights. --depth / --latent_fill / --smote_* are
# deliberately absent: they are what we want to vary over one fixed encoder.
STAGE1_HPARAM_KEYS = ("conv_channels", "segment_hidden", "sequence_hidden", "fc_hidden",
                      "dropout", "kernel_size", "ratio", "lr", "weight_decay")


def stage1_fingerprint(args, hparams, epochs):
    """Short digest of everything that shapes the stage-1 weights, so two different
    backbones can never quietly share a filename in the bank."""
    import hashlib
    payload = {k: hparams[k] for k in STAGE1_HPARAM_KEYS if k in hparams}
    payload["epochs"] = epochs
    payload["dataset"] = args.dataset
    payload["model"] = args.model
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:8]


def stage1_bank_path(root, args, hparams, epochs, seed):
    return os.path.join(
        root,
        f"stage1_{args.dataset}_{args.model}_"
        f"{stage1_fingerprint(args, hparams, epochs)}_seed{seed}.pt")


def resolve_stage1_ckpt(spec, args, hparams, epochs, seed):
    """Path of the banked stage-1 encoder for `seed`. `spec` is either a --save_stage1
    directory or an explicit path containing '{seed}'."""
    if "{seed}" in spec:
        return spec.format(seed=seed)
    if os.path.isdir(spec):
        return stage1_bank_path(spec, args, hparams, epochs, seed)
    raise SystemExit(
        f"--stage1_ckpt {spec!r} is neither an existing directory nor a path template "
        "containing '{seed}'. Every seed needs its own encoder, so a single fixed path "
        "would reuse one seed's weights across all of them.")


def load_stage1(model, path, seed, device):
    """Load banked stage-1 weights into `model`, refusing anything that would quietly
    invalidate the run."""
    import hashlib
    import re

    from analysis.model_utils import kwargs_from_state_dict

    if not os.path.exists(path):
        raise SystemExit(f"[stage1] no banked encoder at {path}\n"
                         "         run the arm once with --save_stage1 <dir> first.")

    # The split is a pure function of the seed (build_loaders -> StratifiedGroupKFold),
    # so seed 0's encoder under seed 1 would have been trained on records sitting in
    # seed 1's *test* fold. Silent test leakage, so this is a hard error.
    stamped = re.search(r"seed(\d+)", os.path.basename(path))
    if stamped is None:
        raise SystemExit(f"[stage1] {path} has no 'seed<N>' in its filename, so it cannot "
                         "be checked against the seed being run. Refusing to load: an "
                         "encoder from another seed was trained on this seed's test fold.")
    if int(stamped.group(1)) != seed:
        raise SystemExit(f"[stage1] {path} is seed {stamped.group(1)} but this is seed "
                         f"{seed}. That encoder saw records in seed {seed}'s test fold.")

    sd = torch.load(path, map_location="cpu")
    want = kwargs_from_state_dict(model.state_dict())
    got = kwargs_from_state_dict(sd)
    if want != got:
        diff = {k: (got[k], want[k]) for k in want if got.get(k) != want[k]}
        raise SystemExit(f"[stage1] architecture mismatch loading {path}\n"
                         f"         checkpoint vs --hparams: {diff}")

    model.load_state_dict(sd)          # strict: a key/shape mismatch must fail loudly
    model.to(device)
    with open(path, "rb") as f:
        digest = hashlib.sha1(f.read()).hexdigest()[:12]
    print(f"[stage1] seed {seed}: loaded frozen encoder {path} (sha1 {digest})")
    return model


def warmup_lr(optimizer, args, steps_per_epoch):
    """Linear learning-rate warm-up over the first --warmup_epochs of optimizer steps. The
    step count lives on the optimizer, so every model's warm-up starts from zero; the
    scheduler's own (epoch-level) learning rate is restored once warm-up is over."""
    warm = int(getattr(args, "warmup_epochs", 0) * steps_per_epoch)
    if warm <= 0:
        return
    step = getattr(optimizer, "_warmup_step", 0)
    if step < warm:
        for g in optimizer.param_groups:
            g.setdefault("warmup_base_lr", g["lr"])
            g["lr"] = g["warmup_base_lr"] * min(1.0, (step + 1) / warm)
    optimizer._warmup_step = step + 1


def train_one_epoch(model, loader, criterion, optimizer, device, args, scheduler, synth=None):
    """One training epoch. If `synth` is an OnlineOversampler, each batch is
    encoded to its depth and extra minority samples are synthesized there; the
    real batch and the synthetic block run through the rest of the network as
    separate `forward_from` calls (they can carry different beat counts), and
    their losses are combined by sample count — identical to a mean over the
    glued batch. Train loss and accuracy are reported from the real logits only."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    if synth is not None:
        synth.start_epoch(model, device)

    for batch in (pbar := tqdm(loader, desc="Train")):
        labels = batch["label"].to(device)
        beats = batch["beats"].to(device)
        rr = batch["rr"].to(device)
        n_real = labels.size(0)

        if synth is not None and synth.active:
            depth = args.depth
            h = model.encode_to(beats, rr, depth=depth)
            # RR is only needed to resume from the segment depth; deeper taps have it baked in.
            real_logits = model.forward_from(h, depth=depth,
                                             rr=rr if depth == "segment" else None)
            real_loss = criterion(real_logits, labels)

            # Synthetic block: one loss per beat-count group (deeper taps yield a
            # single group). Combine by sample count so the batch mean is unchanged.
            syn_groups = synth.step(model, n_real, device)
            if not syn_groups:
                loss = real_loss
            else:
                num, den = n_real * real_loss, n_real
                for h_syn, rr_syn, y_syn in syn_groups:
                    g_logits = model.forward_from(h_syn, depth=depth,
                                                  rr=rr_syn if depth == "segment" else None)
                    g = y_syn.size(0)
                    num = num + g * criterion(g_logits, y_syn)
                    den += g
                loss = num / den
        else:
            real_logits = model(beats, rr)
            real_loss = loss = criterion(real_logits, labels)

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        warmup_lr(optimizer, args, len(loader))
        optimizer.step()

        total_loss += real_loss.item() * n_real
        total += n_real
        correct += (real_logits.argmax(1) == labels).sum().item()

        pbar.set_postfix(loss=total_loss / total, acc=correct / total)

    scheduler.step()

    return total_loss / total, correct / total


def build_online_oversampler(args, train_loader, class_counts, num_classes, seed):
    """Set up on-the-fly latent oversampling for one seed, or None if not requested."""
    
    from resamplers.online_smote import OnlineOversampler

    pcg = {}
    if args.model == "han_pcg":
        from data.utils.pcg_dataset import batch_records
        from models.han_pcg import beat_periods
        pcg = {"batchify": batch_records, "rhythm": beat_periods}
    synth = OnlineOversampler(
        train_loader.dataset.data, class_counts.numpy(), num_classes,
        depth=args.depth, q=args.smote_q, alpha=args.smote_alpha,
        smote_k=args.smote_k, encode_batch=args.smote_encode_batch, random_state=seed, **pcg,
    )

    if synth.active:
        print(f"[online/{args.depth}] {synth.ratio:.3f} synthetic per real sample | "
              f"k={synth.smote_k} | "
              f"class draw weights {np.round(synth.weights, 3).tolist()} | "
              f"per-epoch deficits {synth.deficits.tolist()}")
    else:
        print(f"[online/{args.depth}] training fold already meets the "
              f"q={args.smote_q} target; nothing to synthesize")
    return synth


@torch.no_grad()
def evaluate(model, loader, criterion, device, args, num_classes):
    model.eval()
    total_loss = 0
    total = 0
    all_labels, all_preds, all_probs = [], [], []

    for batch in tqdm(loader, desc="Eval"):
        labels = batch["label"].to(device)

        beats = batch["beats"].to(device)
        rr = batch["rr"].to(device)
        logits = model(beats, rr)

        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)

        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = logits.argmax(1).cpu().numpy()
        labels_np = labels.cpu().numpy()

        all_labels.extend(labels_np)
        all_preds.extend(preds)
        all_probs.extend(probs)

    avg_loss = total_loss / total
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    try:
        y_true = np.eye(num_classes)[all_labels]
        y_score = np.array(all_probs)
        auc_list = []
        for i in range(num_classes):
            if np.any(y_true[:, i]):
                auc_list.append(roc_auc_score(y_true[:, i], y_score[:, i]))
        auc = np.mean(auc_list) if auc_list else float("nan")
    except ValueError:
        auc = float("nan")

    pc_prec, pc_rec, pc_f1, pc_support = precision_recall_fscore_support(
        all_labels, all_preds, labels=list(range(num_classes)),
        average=None, zero_division=0)
    per_class = {"precision": pc_prec, "recall": pc_rec, "f1": pc_f1, "support": pc_support}

    return avg_loss, acc, precision, recall, auc, f1, per_class


@torch.no_grad()
def collect_logits(model, ds, device, batch_size=64):
    """Logits for every record of `ds`, in dataset order (the split file's order).

    Batched by beat count like the eval loaders, but without their shuffle, so it draws from
    no RNG and the rows can be mapped back to records."""
    model.eval()
    by_len = {}
    for i, n in enumerate(ds.num_beats):
        by_len.setdefault(n, []).append(i)

    out = None
    for idxs in by_len.values():
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start:start + batch_size]
            batch = ds.collate([ds[i] for i in chunk])
            logits = model(batch["beats"].to(device), batch["rr"].to(device)).cpu().numpy()
            if out is None:
                out = np.zeros((len(ds), logits.shape[1]), dtype=np.float32)
            out[chunk] = logits
    return out


def save_synth_parents(args, rows, data_list, patient_ids, seed, run_tag, online):
    """Write one seed's synthetic-sample parents. `rows` hold training-fold positions; the
    split file turns them into record ids (indices into the data cache)."""
    train_idx, _, _ = split_indices(args, data_list, patient_ids, seed)
    rows = np.array(rows, dtype=np.float64).reshape(-1, 5 if online else 4)
    cols = dict(zip(("epoch", "cls", "parent_a", "parent_b", "lam") if online
                    else ("cls", "parent_a", "parent_b", "lam"), rows.T))
    out = {k: v.astype(np.int64) for k, v in cols.items() if k != "lam"}
    out["lam"] = cols["lam"].astype(np.float32)
    for k in ("parent_a", "parent_b"):
        out[f"{k}_record"] = train_idx[out[k]]
    os.makedirs(args.save_synth, exist_ok=True)
    path = os.path.join(args.save_synth, f"synth_{run_tag}_seed{seed}.npz")
    np.savez_compressed(path, train_idx=train_idx, **out)
    print(f"[synth] seed {seed}: wrote {len(rows)} synthetic-sample parents to {path}")


def save_run_logits(args, model, val_loader, test_loader, data_list, patient_ids, seed, run_tag,
                    num_classes, device, test_f1):
    """Write one seed's final-model logits. `test_f1_eval` is what evaluate() reported, kept
    beside the logits so the two can be checked against each other later."""
    labels = np.array([r[2] for r in data_list])
    train_idx, val_idx, test_idx = split_indices(args, data_list, patient_ids, seed)

    os.makedirs(args.save_logits, exist_ok=True)
    path = os.path.join(args.save_logits, f"logits_{run_tag}_seed{seed}.npz")
    np.savez_compressed(
        path,
        val_logits=collect_logits(model, val_loader.dataset, device),
        test_logits=collect_logits(model, test_loader.dataset, device),
        val_y=labels[val_idx], test_y=labels[test_idx],
        val_idx=val_idx, test_idx=test_idx,
        natural_train_counts=np.bincount(labels[train_idx], minlength=num_classes),
        test_f1_eval=test_f1,
    )
    print(f"[logits] seed {seed}: wrote {path}")


def build_model_for_trial(args, num_classes, trial):
    if args.model == "han_pcg":
        from models.han_pcg import HANPCG
        # Centred on the sizes the PCG HAN was designed with; CirCor trains on ~1,900 recordings.
        return HANPCG(
            num_classes=num_classes,
            conv_channels=trial.suggest_categorical("conv_channels", [64, 128, 256]),
            state_hidden=trial.suggest_categorical("state_hidden", [64, 128, 256]),
            beat_dim=trial.suggest_categorical("beat_dim", [128, 256, 512]),
            recording_hidden=trial.suggest_categorical("recording_hidden", [64, 128, 256]),
            fc_hidden=trial.suggest_categorical("fc_hidden", [128, 256, 512]),
            ratio=trial.suggest_categorical("ratio", [4, 8, 16]),
            dropout=trial.suggest_float("dropout", 0.2, 0.6),
            beat_norm=args.beat_norm,
            spectral=args.spectral,
        )

    conv_channels = trial.suggest_categorical("conv_channels", [64, 128, 256, 512, 1024])
    segment_hidden = trial.suggest_categorical("segment_hidden", [128, 256, 512, 1024])
    sequence_hidden = trial.suggest_categorical("sequence_hidden", [128, 256, 512, 1024])
    fc_hidden = trial.suggest_categorical("fc_hidden", [256, 512, 1024, 2048])
    kernel_size = trial.suggest_categorical("kernel_size", [7, 13, 19, 25, 31])
    ratio = trial.suggest_categorical("ratio", [4, 8, 16])
    dropout = trial.suggest_float("dropout", 0.2, 0.6)

    from models.han_fixed import HANFixed
    return HANFixed(
        num_classes=num_classes,
        conv_channels=conv_channels,
        segment_hidden=segment_hidden,
        sequence_hidden=sequence_hidden,
        fc_hidden=fc_hidden,
        dropout=dropout,
        kernel_size=kernel_size,
        ratio=ratio,
    )


def run_tune(args, data_list, patient_ids, num_classes, device, class_mapping, raw_list=None):
    import optuna

    tune_dir = args.tune_dir
    os.makedirs(tune_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tune_path = os.path.join(
        tune_dir,
        f"tune_{args.dataset}_{args.model}_{resample_tag(args)}_{args.balance}_{timestamp}.txt")

    with open(tune_path, "w") as f:
        f.write(f"Model: {args.model} | Dataset: {args.dataset}\n")
        f.write(f"Trials: {args.n_trials} | Epochs/trial: {args.tune_epochs} | "
                f"Tuning seed: {args.tune_seed}\n")
        f.write("=" * 60 + "\n\n")

    # One fixed seed, outside the evaluation seeds, for the split and every RNG in the search
    tune_seed = args.tune_seed
    set_seed(tune_seed)
    train_loader, val_loader, _ = build_loaders(
        args, data_list, seed=tune_seed, batch_size=16,
        num_classes=num_classes, patient_ids=patient_ids, raw_list=raw_list,
    )

    tune_class_counts = get_class_counts(train_loader, num_classes)

    # The offline latent arms are two-stage: base training, then a freeze+retrain.
    # random_oversample shares this structure (it duplicates at the same taps), so it is
    # tuned the same way. When tuning those, score the FULL pipeline so Optuna optimizes
    # the retrained result rather than the base model. (raw offline is already faithful via
    # the oversampled loader; online is faithful via the per-batch synth.)
    two_stage = (args.resample in ("offline_smote", "random_oversample")
                 and args.depth != "raw")

    # Frozen-encoder tuning. With a banked stage-1 encoder there is nothing left upstream
    # of the tap to search -- the architecture and stage-1 optimizer settings are already
    # baked into the weights -- so the search collapses to the stage-2 parameters. That is
    # both the cheap thing (one classifier fit per trial instead of a full backbone
    # training) and the correct thing: every arm tuned this way is tuned against the same
    # encoder, so the fill is not confounded with the representation.
    frozen = bool(args.stage1_ckpt)
    stage1_state = None
    if frozen:
        if not two_stage:
            raise SystemExit("--stage1_ckpt during --tune only applies to the offline "
                             "latent arms (--resample offline_smote at a latent --depth); "
                             "there is no stage-2 to tune otherwise.")
        tune_hparams = load_hparams(args)
        probe = build_model(args, num_classes, tune_hparams).to(device)
        # run_tune pins its split to the tuning seed, so it is that seed's encoder that belongs here.
        stage1_state = load_stage1(
            probe, resolve_stage1_ckpt(args.stage1_ckpt, args, tune_hparams, 25, seed=tune_seed),
            tune_seed, device).state_dict()
        stage1_state = {k: v.detach().clone() for k, v in stage1_state.items()}
        del probe

    def objective(trial):
        criterion = build_criterion(args.balance, tune_class_counts, num_classes, device)

        if frozen:
            # No stage 1 at all: replay the banked encoder and score the retrain alone.
            model = build_model(args, num_classes, tune_hparams).to(device)
            model.load_state_dict(stage1_state)
            trial_args = copy.copy(args)
            trial_args.retrain_epochs = trial.suggest_categorical(
                "retrain_epochs", [10, 20, 40, 80])
            model, _ = run_offline_latent_stage(
                model, train_loader, val_loader, trial_args, device, num_classes,
                args.depth, seed=tune_seed,
                retrain_lr=trial.suggest_float("retrain_lr", 1e-4, 1e-1, log=True),
                retrain_wd=trial.suggest_float("retrain_wd", 1e-6, 1e-2, log=True),
                retrain_dropout=trial.suggest_float("retrain_dropout", 0.0, 0.7))
            _, _, _, _, _, val_f1, val_pc = evaluate(
                model, val_loader, criterion, device, args, num_classes)
            for k, v in val_pc.items():
                trial.set_user_attr(f"pc_{k}", np.asarray(v).tolist())
            return val_f1

        # The PCG HAN's range is narrower. Tuned at ~2e-5, cross-entropy, class-balanced and
        # logit-adjusted runs stuck predicting the majority class on some splits (seed 4: val
        # F1 0.57 at 2e-5, 0.87 at 1e-4); tuned above 1e-3, runs died in their first epoch on
        # some splits (beat units off, recording vector constant), even with --beat_norm and
        # warm-up: 1 of 6 splits at 1e-3; at 5e-4 a random-raw run sat at the majority class for
        # 8 epochs (val F1 0.68), none did at 3e-4. One tuning split reveals neither.
        lo, hi = (1e-4, 3e-4) if args.model == "han_pcg" else (1e-5, 5e-3)
        lr = trial.suggest_float("lr", lo, hi, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

        model = build_model_for_trial(args, num_classes, trial).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

        if args.resample == "online_smote":
            synth = build_online_oversampler(args, train_loader, tune_class_counts, num_classes,
                                             seed=tune_seed)
        else:
            synth = None

        # Stage 1: base training. For the two-stage arms, keep the best-by-val-F1 base
        # weights to start the retrain from (mirrors the seed loop in main()).
        best_val_f1 = 0.0
        best_pc = None
        best_base_state = None

        for epoch in range(args.tune_epochs):
            train_one_epoch(model, train_loader, criterion, optimizer, device, args, scheduler, synth=synth)
            _, _, _, _, _, val_f1, val_pc = evaluate(model, val_loader, criterion, device, args, num_classes)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_pc = val_pc
                if two_stage:
                    best_base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

            # Pruning uses the base-training trajectory; the returned score is the
            # two-stage result below, so bad base models still get cut early.
            trial.report(val_f1, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        # Stage 2: retrain downstream of the tap and score the full pipeline.
        if two_stage:
            if best_base_state is not None:
                model.load_state_dict(best_base_state)
            model, _ = run_offline_latent_stage(
                model, train_loader, val_loader, args, device, num_classes, args.depth, seed=tune_seed,
                retrain_lr=trial.suggest_float("retrain_lr", 1e-4, 1e-2, log=True),
                retrain_wd=trial.suggest_float("retrain_wd", 1e-6, 1e-3, log=True),
                retrain_dropout=trial.suggest_float("retrain_dropout", 0.0, 0.6))
            _, _, _, _, _, best_val_f1, best_pc = evaluate(
                model, val_loader, criterion, device, args, num_classes)

        if best_pc is not None:
            for k, v in best_pc.items():
                trial.set_user_attr(f"pc_{k}", np.asarray(v).tolist())

        return best_val_f1

    def log_trial(study, trial):
        if trial.state == optuna.trial.TrialState.FAIL:
            # Free what the failed trial left cached on the GPU before the next one starts
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        with open(tune_path, "a") as f:
            status = {optuna.trial.TrialState.PRUNED: "PRUNED",
                      optuna.trial.TrialState.FAIL: "FAILED (out of GPU memory)"}.get(trial.state, "OK")
            val_f1 = trial.value if trial.value is not None else float("nan")
            f.write(f"Trial {trial.number:>3d} [{status}]  val_f1={val_f1:.4f}\n")
            for k, v in trial.params.items():
                f.write(f"  {k}: {v}\n")
            f.write("\n")

    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    sampler = optuna.samplers.TPESampler(seed=tune_seed)
    if args.tune_storage:
        # Resumable: a job killed at its walltime and resubmitted continues the same study
        # and only runs the trials still missing. A trial cut off mid-run is left RUNNING
        # and is not counted.
        os.makedirs(os.path.dirname(os.path.abspath(args.tune_storage)), exist_ok=True)
        study = optuna.create_study(
            direction="maximize", pruner=pruner, sampler=sampler, load_if_exists=True,
            study_name=f"{args.dataset}_{resample_tag(args)}_{args.balance}",
            storage=f"sqlite:///{os.path.abspath(args.tune_storage)}")
        if study.trials:
            # A fresh sampler on the same seed would replay the trials already run.
            study.sampler = optuna.samplers.TPESampler(seed=tune_seed + len(study.trials))
    else:
        study = optuna.create_study(direction="maximize", pruner=pruner, sampler=sampler)
    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    remaining = args.n_trials - sum(t.state in finished for t in study.trials)
    if remaining < args.n_trials:
        print(f"Resuming study: {args.n_trials - remaining} trials already finished, "
              f"{max(remaining, 0)} to run")
    if remaining > 0:
        # A trial whose settings do not fit on the GPU is recorded as FAIL and the study goes
        # on; failed trials do not count toward --n_trials, so the study still finishes that many.
        while remaining > 0:
            study.optimize(objective, n_trials=remaining, show_progress_bar=True,
                           callbacks=[log_trial], catch=(torch.cuda.OutOfMemoryError,))
            remaining = args.n_trials - sum(t.state in finished for t in study.trials)
            failed = sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials)
            if remaining > 0 and failed >= args.n_trials:
                raise SystemExit(f"[tune] {failed} trials ran out of GPU memory; stopping")

    # Ranked summary
    completed = [t for t in study.trials if t.value is not None]
    completed.sort(key=lambda t: t.value, reverse=True)

    with open(tune_path, "a") as f:
        f.write("=" * 60 + "\n")
        f.write("Ranked Results\n")
        f.write("-" * 60 + "\n")
        for rank, t in enumerate(completed, 1):
            f.write(f"#{rank:>3d}  Trial {t.number:>3d}  val_f1={t.value:.4f}\n")
            for k, v in t.params.items():
                f.write(f"       {k}: {v}\n")
            f.write("\n")

    best = study.best_trial
    print(f"\n{'='*60}")
    print("Hyperparameter search complete")
    print(f"Best val_f1: {best.value:.4f}")
    print("Best params:")
    for k, v in best.params.items():
        print(f"  {k}: {v}")

    # Save best.params (conv_channels, ..., lr, weight_decay) so a later training run
    # can pick it up via --hparams without touching source.
    hparams_dir = args.hparams_dir
    os.makedirs(hparams_dir, exist_ok=True)
    best_params_name = os.path.basename(tune_path).replace(".txt", "_best_params.json")
    best_params_path = os.path.join(hparams_dir, best_params_name)
    # A frozen-encoder search only tuned the stage-2 keys, so fold the backbone it was
    # tuned against back in -- the file has to stay self-contained for --hparams, and the
    # fingerprint that resolves the banked encoder is computed from these same keys.
    best_params = ({**tune_hparams, **best.params} if frozen else best.params)
    with open(best_params_path, "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"Best hyperparameters saved to {best_params_path}")
    if args.hparams_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.hparams_out)), exist_ok=True)
        with open(args.hparams_out, "w") as f:
            json.dump(best_params, f, indent=2)
        best_params_path = args.hparams_out
        print(f"  and to {args.hparams_out}")
    print(f"  -> re-run with: --hparams {best_params_path}")

    # Per-class validation breakdown for the best trial (train counts reflect resampling)
    if "pc_f1" in best.user_attrs:
        idx2name = {v: k for k, v in class_mapping.items()}
        class_names = [str(idx2name.get(i, i)) for i in range(num_classes)]
        table = format_per_class_table(
            "Best trial per-class validation performance",
            class_names, tune_class_counts.numpy(),
            np.array(best.user_attrs["pc_support"]),
            np.array(best.user_attrs["pc_precision"]),
            np.array(best.user_attrs["pc_recall"]),
            np.array(best.user_attrs["pc_f1"]),
            n_col="ValN",
        )
        print("\n" + table)
        with open(tune_path, "a") as f:
            f.write("\n" + "=" * 60 + "\n" + table + "\n")

    print(f"All trial results saved to {tune_path}")


@torch.no_grad()
def extract_latents(model, loader, depth, device):
    """Representations at `depth` for every record in `loader`.

    Segment has to return the RR intervals as well, as the synthesized training examples 
    will be beat representations, and the RR-intervals have been not used yet (they're used
    in the following sequence encoder stage) 
    """
    model.eval()
    if depth in PER_BEAT_DEPTHS:
        # The PCG HAN's second input is frame bounds; its per-beat rhythm is the beat periods.
        rhythm = getattr(model, "beat_rhythm", None)
        records = []
        for batch in tqdm(loader, desc=f"Extract {depth}"):
            rr = batch["rr"].to(device)
            h = model.encode_to(batch["beats"].to(device), rr, depth=depth).cpu().numpy()
            rr = (rr if rhythm is None else rhythm(rr)).cpu().numpy()
            labels = batch["label"].numpy()
            records += [(h[i], rr[i], int(labels[i])) for i in range(len(labels))]
        return records

    feats, labs = [], []
    for batch in tqdm(loader, desc=f"Extract {depth}"):
        h = model.encode_to(batch["beats"].to(device), batch["rr"].to(device), depth=depth)
        feats.append(h.cpu())
        labs.append(batch["label"])
    return torch.cat(feats).numpy(), torch.cat(labs).numpy()


def extract_latents_ordered(model, ds, depth, device, batch_size=64):
    """`extract_latents` over every record of `ds`, returned in dataset order (the training
    fold's order in the split file), so a synthetic sample's parents can be named by record.
    Batched by beat count without shuffling, so it draws from no RNG."""
    by_len = {}
    for i, n in enumerate(ds.num_beats):
        by_len.setdefault(n, []).append(i)
    batches = [idxs[s:s + batch_size] for idxs in by_len.values()
               for s in range(0, len(idxs), batch_size)]
    order = np.array([i for b in batches for i in b])
    loader = torch.utils.data.DataLoader(ds, batch_sampler=batches, collate_fn=ds.collate)
    out = extract_latents(model, loader, depth, device)
    inv = np.argsort(order)
    if depth in PER_BEAT_DEPTHS:
        return [out[i] for i in inv]
    return out[0][inv], out[1][inv]


def dump_stage1_latents(args, model, train_loader, val_loader, seed, run_tag, device,
                        class_mapping=None):
    """Write this seed's stage-1 representations on disk, at every latent depth.

    The offline latent arms interpolate in exactly this space, so this is the material a
    non-convexity probe needs: the real training fold (which is what the augmenters select
    parents from), the validation fold (a like-for-like real null that no arm ever
    synthesizes), their labels, and -- at `segment` -- the RR intervals, which that
    augmenter interpolates alongside the embeddings.

    Stage 1 trains the same way whichever arm is being run (resampling only starts after
    extraction), so one dump serves the measurement for every arm. The augmenters replay
    their RNG off the record order, which is why the folds are stored in loader order.
    """
    import pickle

    os.makedirs(args.dump_latents, exist_ok=True)
    out = {"meta": {
        "dataset": args.dataset, "model": args.model, "tag": resample_tag(args),
        "resample": args.resample, "depth": getattr(args, "depth", None),
        "balance": args.balance, "sampler": getattr(args, "sampler", None),
        "smote_k": args.smote_k, "smote_q": args.smote_q, "smote_alpha": args.smote_alpha,
        "seed": seed, "run_tag": run_tag, "hparams": load_hparams(args),
        "class_mapping": dict(class_mapping or {}),
    }}
    # The encoder that produced these latents. train.py deletes each seed's checkpoint after
    # testing, so this is the only copy that is guaranteed to pair with the dump -- the
    # downstream layers are needed to score synthetic latents (analysis/synth_mechanism.py).
    out["state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    for depth in getattr(model, "depths", ECG_DEPTHS):
        tr = extract_latents(model, train_loader, depth, device)
        va = extract_latents(model, val_loader, depth, device)
        if depth in PER_BEAT_DEPTHS:
            # Variable-length per-record sequences, so stored as lists (pickle, not npz).
            out[depth] = {
                "train_h": [h for h, _, _ in tr], "train_rr": [r for _, r, _ in tr],
                "train_y": np.array([y for _, _, y in tr]),
                "val_h": [h for h, _, _ in va], "val_rr": [r for _, r, _ in va],
                "val_y": np.array([y for _, _, y in va]),
            }
        else:
            out[depth] = {"train_x": tr[0], "train_y": tr[1],
                          "val_x": va[0], "val_y": va[1]}

    path = os.path.join(args.dump_latents, f"latents_{run_tag}_seed{seed}.pkl")
    with open(path, "wb") as f:
        pickle.dump(out, f, protocol=4)
    mb = os.path.getsize(path) / 1e6
    print(f"[latents] seed {seed}: wrote {path} ({mb:.1f} MB)")


def _balanced_segment_loader(records, num_classes, args, seed, batch_size=128, parents=None):
    """Retrain model at the segment level"""
    from data.utils.dataset_class import ECGDataset
    from data.utils.sampler import LengthBucketBatchSampler
    from data.utils.collate_fns import collate_by_num_beats

    if args.resample == "random_oversample":
        from resamplers.random_oversample import oversample_latent_segments
        balanced = oversample_latent_segments(records, q=args.smote_q, random_state=seed)
    else:
        from resamplers.latent_smote import smote_latent_segments
        balanced = smote_latent_segments(
            records, k_neighbors=args.smote_k, q=args.smote_q, random_state=seed,
            alpha=args.smote_alpha, parents=parents,
        )

    ds = ECGDataset(balanced)

    sampler = LengthBucketBatchSampler(ds.num_beats, batch_size=batch_size,
                                       drop_last=False)
    loader = torch.utils.data.DataLoader(ds, batch_sampler=sampler,
                                         collate_fn=collate_by_num_beats)
    counts = torch.bincount(torch.tensor([int(r[2]) for r in balanced]),
                            minlength=num_classes)
    return loader, counts


def _balanced_vector_loader(feats, labs, num_classes, args, seed, batch_size=256, parents=None):
    """Retrain model at the record/penultimate level"""
    if getattr(args, "latent_fill", "smote") == "cb_sampler":
        # Literal cRT (Kang et al.): no synthesis at all. The retrain sees only real
        # features, drawn class-balanced, so any gap against the SMOTE arm at this depth
        # is what interpolation buys over simply rebalancing.
        labs_t = torch.tensor(labs, dtype=torch.long)
        ds = torch.utils.data.TensorDataset(
            torch.tensor(feats, dtype=torch.float32), labs_t)

        real_counts = torch.bincount(labs_t, minlength=num_classes)
        weights = (1.0 / real_counts.clamp(min=1).float())[labs_t]

        # Seeded per seed for the same reason smote_latent is: otherwise every seed
        # retrains on the same draw and the reported std understates the method's variance.
        generator = torch.Generator().manual_seed(seed)
        sampler = torch.utils.data.WeightedRandomSampler(
            weights, num_samples=len(labs_t), replacement=True, generator=generator)
        loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, sampler=sampler)

        # Expected draws per class per epoch. The epoch stays at N real samples (faithful
        # to Kang et al.), so unlike the SMOTE arm this does not grow the training set --
        # it re-weights which of it is seen. Reporting the expectation keeps TrainN honest
        # and lets --balance compose correctly; the old code returned ones() here, which
        # made both wrong.
        present = int((real_counts > 0).sum())
        expected = torch.where(real_counts > 0,
                               torch.full_like(real_counts, len(labs_t) // max(present, 1)),
                               torch.zeros_like(real_counts))
        print(f"[cRT/cb_sampler] class-balanced sampling over {len(labs_t)} real "
              f"penultimate features (no synthesis); ~{len(labs_t) // max(present, 1)} "
              f"draws per class per epoch across {present} classes")
        return loader, expected

    if args.resample == "random_oversample":
        from resamplers.random_oversample import oversample_latent
        feats_bal, labs_bal = oversample_latent(
            feats, labs, q=args.smote_q, random_state=seed)
    else:
        from resamplers.latent_smote import smote_latent
        feats_bal, labs_bal = smote_latent(
            feats, labs, k_neighbors=args.smote_k, q=args.smote_q, random_state=seed,
            alpha=args.smote_alpha, parents=parents,
        )
    labs_bal_t = torch.tensor(labs_bal, dtype=torch.long)
    ds = torch.utils.data.TensorDataset(torch.tensor(feats_bal, dtype=torch.float32), labs_bal_t)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
    return loader, torch.bincount(labs_bal_t, minlength=num_classes)


def run_offline_latent_stage(model, train_loader, val_loader, args, device, num_classes, depth,
                             seed, retrain_lr=1e-3, retrain_wd=3e-5, retrain_dropout=None,
                             ckpt_path=None, patience=10, parents=None):
    """Two-stage retrain at `depth`. If `parents` is a list, the synthesis appends one
    (class, parent_a, parent_b, lambda) row per synthetic sample, parents as training-fold
    positions."""
    lr = retrain_lr if retrain_lr is not None else 1e-3
    wd = retrain_wd if retrain_wd is not None else 3e-5
    head = model.modules_after(depth)

    # 1. Freeze the encoder up to `depth`; only the downstream layers train.
    for p in model.parameters():
        p.requires_grad = False

    head_params = []
    for m in head:
        for p in m.parameters():
            p.requires_grad = True
            head_params.append(p)

    # 2. Extract the train fold's representations at `depth` (encoder in eval mode), in
    #    training-fold order so synthetic samples' parents map back to records.
    latents = extract_latents_ordered(model, train_loader.dataset, depth, device)

    # 3. Build the balanced retraining stream. The synthesis is seeded per seed so
    #    each seed trains on a different balanced set -- otherwise the reported
    #    mean +/- std over seeds understates the variance of the method.
    if depth in PER_BEAT_DEPTHS:
        loader, counts = _balanced_segment_loader(latents, num_classes, args, seed,
                                                  parents=parents)
    else:
        loader, counts = _balanced_vector_loader(*latents, num_classes, args, seed,
                                                 parents=parents)

    criterion = build_criterion(args.balance, counts, num_classes, device)

    # 4. Reinitialize every layer downstream of `depth` / bump dropout, then retrain them.
    #    Mirrors stage 1: grad clipping at 1.0 and a StepLR schedule, plus early stopping
    #    since a frozen-feature head converges fast.
    if retrain_dropout is not None:
        model.dropout.p = float(retrain_dropout)
    for m in head:
        for sub in m.modules():
            if hasattr(sub, "reset_parameters"):
                sub.reset_parameters()

    optimizer = torch.optim.Adam(head_params, lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # Best-by-val-F1 retrained model is checkpointed to `ckpt_path` on disk when one
    # is given (the seed loop), else kept in memory (tuning, to avoid a file per
    # trial). The final model is the best retrain epoch -- the stage-1 head is not a
    # candidate. Patience is measured against this same running best.
    best_val_f1, best_state = 0.0, None
    stale_epochs = 0
    for epoch in range(args.retrain_epochs):
        model.train()   # dropout active downstream; the frozen encoder is not run here
        for batch in loader:
            if depth in PER_BEAT_DEPTHS:
                hb = batch["beats"].to(device)
                rrb = batch["rr"].to(device) # RR is still used in the segment oversampling
                yb = batch["label"].to(device)
            else:
                hb, yb = batch
                hb, yb, rrb = hb.to(device), yb.to(device), None
            loss = criterion(model.forward_from(hb, depth=depth, rr=rrb), yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params, max_norm=1.0)
            optimizer.step()
        scheduler.step()

        _, _, _, _, _, val_f1, _ = evaluate(model, val_loader, criterion, device, args, num_classes)
        print(f"  [offline/{depth}] retrain epoch {epoch+1}/{args.retrain_epochs} "
              f"val_f1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            stale_epochs = 0
            if ckpt_path is not None:
                torch.save(model.state_dict(), ckpt_path)
                print(f"    Saved best retrained model (val_f1={val_f1:.4f})")
            else:
                best_state = [{k: v.detach().clone() for k, v in m.state_dict().items()}
                              for m in head]
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"    Early stop: no val_f1 gain in {patience} epochs "
                      f"(best={best_val_f1:.4f})")
                break

    # 5. Restore the best-by-val-F1 retrained weights.
    if ckpt_path is not None and best_val_f1 > 0:
        model.load_state_dict(torch.load(ckpt_path))
    elif best_state is not None:
        for m, state in zip(head, best_state):
            m.load_state_dict(state)
    return model, counts


def main():
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    raw_list = None
    records_for = None   # seed -> records, for data whose records differ by seed (PCG)
    if args.data_cache:
        import pickle
        with open(args.data_cache, "rb") as f:
            cache = pickle.load(f)
        patient_ids = cache["patient_ids"]
        num_classes, class_mapping = cache["num_classes"], cache["class_mapping"]
        if args.model == "han_pcg":
            # Each split seed has its own segmenter, so the beat bounds are per seed
            from data.utils.pcg_dataset import records_for_seed
            records_for = lambda s: records_for_seed(cache, s)
            data_list = None
            print(f"Loaded {len(cache['audio'])} recordings from {args.data_cache} "
                  f"(segmentations for seeds {sorted(cache['beats'])})")
        else:
            data_list = cache["records"]
            print(f"Loaded {len(data_list)} preprocessed records from {args.data_cache}")
    else:
        # Load raw data
        if args.dataset == "sph":
            data_list, patient_ids, num_classes, class_mapping = load_sph_dataset(args.data_path)
        elif args.dataset == "cinc":
            data_list, patient_ids, num_classes, class_mapping = load_cinc_dataset(args.data_path)
        elif args.dataset == "chapman":
            data_list, patient_ids, num_classes, class_mapping = load_chapman_dataset(args.data_path)

        # Extraction drops any record whose beats come back None, so it also returns the kept
        # source indices -- the only way to recover a per-record companion array aligned with the
        # extracted records. `data_list` still holds the raw pre-segmentation ECGs here.
        extracted, patient_ids, kept_idx = extract_all_beats(
            data_list, patient_ids=patient_ids, return_indices=True)

        # Only the raw-interpolation arm blends pre-segmentation signals, and holding every raw
        # ECG for the whole run costs roughly what the beat store does -- so every other arm drops
        # them here, exactly as before.
        # data_list entries are (ecg, label); keep only the (n_leads, n_samples) signal.
        raw_list = ([data_list[i][0] for i in kept_idx]
                    if args.raw_fill == "interp" else None)
        data_list = extracted

    if args.tune:
        if records_for:
            data_list = records_for(args.tune_seed)
        run_tune(args, data_list, patient_ids, num_classes, device, class_mapping,
                 raw_list=raw_list)
        return

    hparams = load_hparams(args)

    # Prepare output file
    seeds = [int(s) for s in args.seeds.split(",")]
    snapshot_epochs = ({int(e) for e in args.snapshot_epochs.split(",")}
                       if args.snapshot_epochs else set())
    metric_names = ["loss", "acc", "precision", "recall", "f1", "auc"]
    all_results = []
    # Per-class accumulators (one row per seed): train counts + test support/metrics
    pc_train, pc_support, pc_prec, pc_rec, pc_f1 = [], [], [], [], []

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = resample_tag(args)
    run_tag = f"{args.dataset}_{args.model}_{tag}_{args.balance}_{timestamp}"
    out_path = os.path.join(args.output_dir, f"results_{run_tag}.txt")

    with open(out_path, "w") as f:
        f.write(f"Model: {args.model} | Dataset: {args.dataset} | "
                f"Resample: {tag} | Balance: {args.balance}\n")
        f.write(f"Seeds: {seeds}\n")
        f.write("=" * 60 + "\n\n")

    # Loop over 10 seeds
    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"  SEED {seed}")
        print(f"{'='*60}\n")

        set_seed(seed)
        if records_for:
            data_list = records_for(seed)

        train_loader, val_loader, test_loader = build_loaders(
            args, data_list, seed, batch_size=16,
            num_classes=num_classes, patient_ids=patient_ids, raw_list=raw_list,
        )

        model = build_model(args, num_classes, hparams).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=hparams["lr"], weight_decay=hparams["weight_decay"])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
        class_counts = get_class_counts(train_loader, num_classes)
        criterion = build_criterion(args.balance, class_counts, num_classes, device)
        synth = (build_online_oversampler(args, train_loader, class_counts, num_classes, seed)
                 if args.resample == "online_smote" else None)

        best_val_f1 = 0
        epochs = 25
        ckpt_path = os.path.join(args.output_dir, f"best_model_{run_tag}_seed{seed}.pt")

        if args.stage1_ckpt:
            # Replaying a banked encoder: stage 1 is skipped entirely, so this arm runs on
            # byte-identical frozen representations to whichever arm banked them.
            model = load_stage1(
                model,
                resolve_stage1_ckpt(args.stage1_ckpt, args, hparams, epochs, seed),
                seed, device)
            torch.save(model.state_dict(), ckpt_path)
        else:
            for epoch in range(epochs):
                train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, args, scheduler, synth=synth)
                val_loss, val_acc, val_prec, val_rc, val_auc, val_f1, _ = evaluate(model, val_loader, criterion, device, args, num_classes)

                # Report what the first epoch actually synthesized (measured, not requested).
                if synth is not None and epoch == 0:
                    print(synth.report())

                print(f"[Seed {seed}] Epoch {epoch+1}/{epochs} | "
                      f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} "
                      f"Prec: {val_prec:.4f} Rec: {val_rc:.4f} F1: {val_f1:.4f} AUC: {val_auc:.4f}")

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    torch.save(model.state_dict(), ckpt_path)
                    print(f"  Saved best model (val_f1={val_f1:.4f})")

                if epoch + 1 in snapshot_epochs:
                    snap_dir = os.path.join(args.output_dir, "snapshots")
                    os.makedirs(snap_dir, exist_ok=True)
                    torch.save(model.state_dict(), os.path.join(
                        snap_dir, f"model_{run_tag}_seed{seed}_epoch{epoch + 1}.pt"))

            model.load_state_dict(torch.load(ckpt_path))

        # Bank the stage-1 weights BEFORE the retrain below overwrites ckpt_path with the
        # stage-2 model, so another arm can replay this exact encoder.
        if args.save_stage1:
            os.makedirs(args.save_stage1, exist_ok=True)
            bank_path = stage1_bank_path(args.save_stage1, args, hparams, epochs, seed)
            torch.save(model.state_dict(), bank_path)
            print(f"[stage1] seed {seed}: banked encoder -> {bank_path}")

        # The stage-1 encoder is now final for this seed (trained, or replayed from a bank),
        # so any arm can dump the space its offline variant would interpolate in.
        if args.dump_latents:
            dump_stage1_latents(args, model, train_loader, val_loader, seed, run_tag,
                                device, class_mapping)

        # Offline two-stage arm: freeze the encoder up to --depth, resample the
        # representations there (SMOTE or random oversampling), retrain everything downstream.
        report_counts = class_counts
        offline_parents = []

        if args.resample in ("offline_smote", "random_oversample") and args.depth != "raw":
            # A frozen-encoder tune (cRT) searches retrain_epochs too, so use the tuned value.
            stage_args = copy.copy(args)
            if "retrain_epochs" in hparams:
                stage_args.retrain_epochs = int(hparams["retrain_epochs"])
            model, report_counts = run_offline_latent_stage(
                model, train_loader, val_loader, stage_args, device, num_classes, args.depth, seed,
                ckpt_path=ckpt_path, retrain_lr=hparams.get("retrain_lr"),
                retrain_wd=hparams.get("retrain_wd"), retrain_dropout=hparams.get("retrain_dropout"),
                parents=offline_parents)

        test_loss, test_acc, test_prec, test_rc, test_auc, test_f1, test_pc = evaluate(model, test_loader, criterion, device, args, num_classes)
        print(f"[Seed {seed}] Test Loss: {test_loss:.4f} Acc: {test_acc:.4f} "
              f"Prec: {test_prec:.4f} Rec: {test_rc:.4f} F1: {test_f1:.4f} AUC: {test_auc:.4f}")

        if args.save_synth:
            rows, online = ((synth.parents, True) if synth is not None
                            else (offline_parents, False))
            if rows:
                save_synth_parents(args, rows, data_list, patient_ids, seed, run_tag, online)

        if args.save_logits:
            save_run_logits(args, model, val_loader, test_loader, data_list, patient_ids, seed,
                            run_tag, num_classes, device, test_f1)

        results = {"loss": test_loss, "acc": test_acc, "precision": test_prec,
                   "recall": test_rc, "f1": test_f1, "auc": test_auc}
        all_results.append(results)

        # TrainN reflects resampling: post-oversampling counts for the two-stage latent
        # arms, the (already resampled) loader counts otherwise.
        pc_train.append(report_counts.numpy())
        pc_support.append(test_pc["support"])
        pc_prec.append(test_pc["precision"])
        pc_rec.append(test_pc["recall"])
        pc_f1.append(test_pc["f1"])
        

        with open(out_path, "a") as f:
            f.write(f"Seed {seed}\n")
            f.write("-" * 40 + "\n")
            for k in metric_names:
                f.write(f"  {k:>10s}: {results[k]:.4f}\n")
            f.write("\n")

    
        if os.path.exists(ckpt_path) and not args.keep_ckpt:
            os.remove(ckpt_path)
  

    with open(out_path, "a") as f:
        f.write("=" * 60 + "\n")
        f.write("Averaged Results (mean +/- std)\n")
        f.write("-" * 60 + "\n")
        for m in metric_names:
            vals = [r[m] for r in all_results]
            f.write(f"  {m:>10s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}\n")

    # Per-class test breakdown aggregated across seeds (TrainN reflects resampling)
    idx2name = {v: k for k, v in class_mapping.items()}
    class_names = [str(idx2name.get(i, i)) for i in range(num_classes)]
    train_arr, sup_arr = np.stack(pc_train), np.stack(pc_support)
    prec_arr, rec_arr, f1_arr = np.stack(pc_prec), np.stack(pc_rec), np.stack(pc_f1)
    table = format_per_class_table(
        "Per-class test performance (mean±std over seeds)",
        class_names,
        train_arr.mean(0), sup_arr.mean(0),
        prec_arr.mean(0), rec_arr.mean(0), f1_arr.mean(0),
        train_std=train_arr.std(0), support_std=sup_arr.std(0),
        precision_std=prec_arr.std(0), recall_std=rec_arr.std(0), f1_std=f1_arr.std(0),
    )
    print("\n" + table)
    with open(out_path, "a") as f:
        f.write("\n" + "=" * 60 + "\n" + table + "\n")

    print(f"\nAll results saved to {out_path}")


if __name__ == "__main__":
    main()