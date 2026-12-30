"""Synthetic-sample sets for the geometry analysis (P3), on three kinds of encoder.

For a dataset, seed and depth (q = 0.50 throughout):

  "frozen"   the stage-one model of the two-stage arm at that depth, with the synthetic samples
             that run actually trained on (rebuilt from its logged parents and lambdas).
  "otf"      the final on-the-fly model at that depth. Its training-time samples cannot be
             rebuilt (the encoder moved every step), so the two-stage synthesis rule is applied
             in its final representation: same neighbour search, same targets, same seed.
  "good_ce"  the stage-one model of the L4 two-stage arm, used at that depth: a cross-entropy
             model that never saw a synthetic sample and scores in the top band. Same synthesis
             rule applied in its representation. It separates "trained with synthesis"
             from "a good encoder".

Each set carries the real training representations, the pairs, the synthetic samples, and the
model whose downstream layers score them.
"""
import os

import numpy as np

import mech_utils as U
import levels as L
from resamplers.latent_smote import segment_summary

ENCODERS = ("frozen", "otf", "good_ce")
ENCODER_LABEL = {"frozen": "two-stage stage one", "otf": "on-the-fly final",
                 "good_ce": "good CE model (L4 arm stage one)"}
Q = "0.50"


def model_path(ds, seed, depth, encoder):
    if encoder == "frozen":
        return U.find_run(ds, U.arm_tag("offline", depth, Q), seed)["stage1"]
    if encoder == "otf":
        return U.find_run(ds, U.arm_tag("online", depth, Q), seed)["model"]
    return U.find_run(ds, U.arm_tag("offline", "penultimate", Q), seed)["stage1"]


def _segments(ds, seed, path, part, device):
    """Per-beat L2 sequences of one fold, cached as float16 (they are large)."""
    name = os.path.splitext(os.path.basename(path))[0]
    f = os.path.join(L.CACHE, ds, f"{name}__{part}__segments.npz")
    if os.path.exists(f):
        with np.load(f) as z:
            flat, lens = z["flat"].astype(np.float32), z["lens"]
    else:
        idx = U.load_split(ds, seed)[("train", "val", "test").index(part)]
        model = L.load_model(path, device)
        seg = L.encode(model, L.dataset(ds, idx), device, depths=("segment",))["segment"]
        lens = np.array([len(h) for h in seg])
        flat = np.concatenate(seg)
        L.save_npz(f, flat=flat.astype(np.float16), lens=lens)
        flat = flat.astype(np.float16).astype(np.float32)   # same values as a later cached load
    ends = np.cumsum(lens)
    return [flat[e - n:e] for e, n in zip(ends, lens)]


def fold(ds, seed, depth, encoder, part, device):
    """Real representations of one fold at `depth` under one encoder: {"x" (vectors; at L2 the
    beat summary), "y", and at L2 also "seg" (list of per-beat arrays) and "rr"}."""
    path = model_path(ds, seed, depth, encoder)
    r = L.cached_reps(ds, seed, path, part, device)
    out = {"y": r["y"], "logits": r["logits"]}
    if depth == "segment":
        idx = U.load_split(ds, seed)[("train", "val", "test").index(part)]
        records = U.load_cache(ds)["records"]
        out["seg"] = _segments(ds, seed, path, part, device)
        out["rr"] = [np.asarray(records[i][1], dtype=np.float32) for i in idx]
        out["x"] = np.stack([segment_summary(h) for h in out["seg"]]).astype(np.float32)
    else:
        out["x"] = r[depth]
    return out


def load(ds, seed, depth, encoder, device):
    """One synthetic-sample set. Keys: train (see `fold`), pairs {cls, parent_a, parent_b, lam}
    (training-fold positions), syn_x (vectors; beat summaries at L2), syn_seg and syn_rr (L2
    only), model (for the downstream layers), logged (whether the pairs are a run's own)."""
    path = model_path(ds, seed, depth, encoder)
    train = fold(ds, seed, depth, encoder, "train", device)
    if encoder == "frozen":
        with np.load(U.find_run(ds, U.arm_tag("offline", depth, Q), seed)["synth"]) as z:
            pairs = {k: z[k] for k in ("cls", "parent_a", "parent_b", "lam")}
    else:
        reps = {"y": train["y"]}
        if depth == "segment":
            reps.update(segment=train["seg"], rr=train["rr"])
        else:
            reps[depth] = train["x"]
        pairs = L.resynthesize_offline(reps, depth, seed, float(Q))
    out = {"train": train, "pairs": pairs, "logged": encoder == "frozen",
           "model": L.load_model(path, device), "path": path}
    if depth == "segment":
        out["syn_seg"], out["syn_rr"] = L.blend(train["seg"], depth, pairs["parent_a"],
                                                pairs["parent_b"], pairs["lam"], rr=train["rr"])
        out["syn_x"] = np.stack([segment_summary(h) for h in out["syn_seg"]]).astype(np.float32)
    else:
        out["syn_x"] = L.blend(train["x"], depth, pairs["parent_a"], pairs["parent_b"], pairs["lam"])
    return out


def downstream(s, depth, x, device, seg=None, rr=None):
    """Predicted class of representations at `depth` under the set's own model."""
    if depth == "segment":
        return L.forward_from(s["model"], seg, depth, device, rr=rr).argmax(1)
    return L.forward_from(s["model"], x, depth, device).argmax(1)
