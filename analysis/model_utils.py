"""Rebuild a trained HANFixed from a checkpoint and run its depth taps.

The architecture is read straight off the state-dict shapes, so a checkpoint
loads without needing its matching hparams JSON.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from collections import defaultdict

from models.han_fixed import HANFixed


def hanfixed_kwargs_from_state_dict(sd):
    conv_channels, _, kernel_size = sd["conv1d.weight"].shape
    mid = sd["channel_attention.mlp.0.weight"].shape[0]
    return dict(
        num_classes=sd["classifier.weight"].shape[0],
        conv_channels=int(conv_channels),
        kernel_size=int(kernel_size),
        ratio=int(round(conv_channels / mid)),
        segment_hidden=int(sd["lstm_segment.weight_hh_l0"].shape[1]),
        sequence_hidden=int(sd["lstm_sequence.weight_hh_l0"].shape[1]),
        fc_hidden=int(sd["fc.weight"].shape[0]),
    )


def load_hanfixed(ckpt_path, device="cuda"):
    sd = torch.load(ckpt_path, map_location="cpu")
    kw = hanfixed_kwargs_from_state_dict(sd)
    model = HANFixed(**kw)
    model.load_state_dict(sd)
    model.eval().to(device)
    return model, kw


def hanpcg_kwargs_from_state_dict(sd):
    conv_channels = sd["frontend.2.0.weight"].shape[0]
    mid = sd["channel_attention.mlp.0.weight"].shape[0]
    return dict(
        num_classes=sd["classifier.weight"].shape[0],
        conv_channels=int(conv_channels),
        ratio=int(round(conv_channels / mid)),
        state_hidden=int(sd["lstm_state.weight_hh_l0"].shape[1]),
        beat_dim=int(sd["beat_mlp.0.weight"].shape[0]),
        recording_hidden=int(sd["lstm_recording.weight_hh_l0"].shape[1]),
        fc_hidden=int(sd["fc.weight"].shape[0]),
        beat_norm="beat_mlp.3.weight" in sd,
        spectral="spec_proj.1.weight" in sd,
    )


def kwargs_from_state_dict(sd):
    """Architecture of either HAN, read off its state dict (the PCG HAN has a state level)."""
    if "lstm_state.weight_hh_l0" in sd:
        return hanpcg_kwargs_from_state_dict(sd)
    return hanfixed_kwargs_from_state_dict(sd)


def load_model(ckpt_path, device="cuda"):
    """Either HAN from a checkpoint: the PCG HAN (models/han_pcg.py) if it has a conv front end
    and state level, the ECG HAN otherwise."""
    sd = torch.load(ckpt_path, map_location="cpu")
    if "lstm_state.weight_hh_l0" not in sd:
        return load_hanfixed(ckpt_path, device)
    from models.han_pcg import HANPCG
    kw = hanpcg_kwargs_from_state_dict(sd)
    model = HANPCG(**kw)
    model.load_state_dict(sd)
    model.eval().to(device)
    return model, kw


@torch.no_grad()
def encode_pool(model, records, depths=("sequence", "penultimate"),
                device="cuda", max_beats_per_batch=600):
    """Depth-tap representations for a list of {beats, rr, ...} dicts.

    Records are bucketed by beat count so every model pass is uniform-length.
    Returns {depth: (N, D) array} aligned to `records`.
    """
    by_len = defaultdict(list)
    for i, r in enumerate(records):
        by_len[r["n_beats"]].append(i)

    out = {d: [None] * len(records) for d in depths}
    done = 0
    for S, idxs in sorted(by_len.items()):
        step = max(1, max_beats_per_batch // max(S, 1))
        for k in range(0, len(idxs), step):
            chunk = idxs[k:k + step]
            beats = torch.from_numpy(
                np.stack([records[i]["beats"] for i in chunk]).astype(np.float32)).to(device)
            rr = torch.from_numpy(
                np.stack([records[i]["rr"] for i in chunk]).astype(np.float32)).to(device)
            for d in depths:
                h = model.encode_to(beats, rr, depth=d).cpu().numpy()
                for pos, i in enumerate(chunk):
                    out[d][i] = h[pos]
            del beats, rr
            done += len(chunk)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"  encoded {done}/{len(records)}")
    return {d: np.stack(v) for d, v in out.items()}


@torch.no_grad()
def encode_pool_segments(model, records, device="cuda", max_beats_per_batch=600):
    """Per-beat ('segment' depth) embeddings for a list of {beats, rr, n_beats} dicts.

    Unlike `encode_pool`, this tap is variable-length -- one (S_i, 2*segment_hidden)
    array per record -- so the result is a list aligned to `records`, not a stacked
    array. RR is carried alongside because it has not been consumed at this depth
    (it enters at the sequence stage).

    Returns [(h (S, D) float32, rr (S,) float32), ...].
    """
    by_len = defaultdict(list)
    for i, r in enumerate(records):
        by_len[r["n_beats"]].append(i)

    out = [None] * len(records)
    done = 0
    for S, idxs in sorted(by_len.items()):
        step = max(1, max_beats_per_batch // max(S, 1))
        for k in range(0, len(idxs), step):
            chunk = idxs[k:k + step]
            beats = torch.from_numpy(
                np.stack([records[i]["beats"] for i in chunk]).astype(np.float32)).to(device)
            rr = torch.from_numpy(
                np.stack([records[i]["rr"] for i in chunk]).astype(np.float32)).to(device)
            h = model.encode_to(beats, rr, depth="segment").cpu().numpy()
            for pos, i in enumerate(chunk):
                out[i] = (h[pos].astype(np.float32),
                          np.asarray(records[i]["rr"], dtype=np.float32))
            del beats, rr
            done += len(chunk)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"  encoded {done}/{len(records)}")
    return out
