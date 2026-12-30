"""The level interface: representations at a depth, and the forward pass from a depth.

    L2 "segment"      per-beat embeddings, one (S, D) array per record, with the record's RR
    L3 "sequence"     record vector (D,)
    L4 "penultimate"  fc features (D,)

`encode` runs a model up to every latent depth in one pass; `forward_from` runs the layers
after a depth. Both keep dataset order (the split file's order), so rows map to records and to
the parents named in the synthesis logs. Nothing here trains or writes outside
analysis/mechanisms/.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

import mech_utils as U
from analysis.model_utils import load_hanfixed
from data.utils.dataset_class import ECGDataset
from resamplers.latent_smote import (fit_search_basis, segment_search_feats, segment_summary,
                                     smote_latent, smote_latent_segments)
from resamplers.smote import _neighbours

PER_BEAT = ("segment",)


def gpu(cap_gb=20, index="1"):
    """The analysis device. Uses GPU 1 (GPU 0 drives a display) under a memory cap: on Windows
    an uncapped job that overflows the card spills into system RAM instead of failing."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", index)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb / total), 0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return torch.device("cuda")


# Parameters below each depth: the part a two-stage run freezes
ENCODER_PREFIXES = {
    "segment": ("conv1d.", "channel_attention.", "lstm_segment.", "time_distributed_attention."),
    "sequence": ("conv1d.", "channel_attention.", "lstm_segment.", "time_distributed_attention.",
                 "lstm_sequence.", "final_attention."),
    "penultimate": ("conv1d.", "channel_attention.", "lstm_segment.",
                    "time_distributed_attention.", "lstm_sequence.", "final_attention.", "fc."),
}


def load_model(path, device, freeze_below=None):
    """A saved model in eval mode. `freeze_below=<depth>` marks the parameters below that depth
    as not requiring gradients, as they were when a two-stage run computed its saved logits.
    That changes no value in exact arithmetic, but cuDNN runs an LSTM whose weights do not
    require gradients through a different code path, and the two paths differ in the fourth
    significant digit. Reproducing a two-stage run's logits bit for bit needs the same path."""
    model, _ = load_hanfixed(path, device=str(device))
    if freeze_below is not None:
        for name, p in model.named_parameters():
            if name.startswith(ENCODER_PREFIXES[freeze_below]):
                p.requires_grad = False
    return model.eval()


def dataset(ds_name, idx):
    """ECGDataset over the cache records at positions `idx`, in that order."""
    records = U.load_cache(ds_name)["records"]
    return ECGDataset([records[i] for i in idx])


def ordered_batches(ds, batch_size=64):
    """The batches train.py's collect_logits and extract_latents_ordered use: records grouped
    by beat count in dataset order, no shuffling."""
    by_len = {}
    for i, n in enumerate(ds.num_beats):
        by_len.setdefault(n, []).append(i)
    return [idxs[s:s + batch_size] for idxs in by_len.values()
            for s in range(0, len(idxs), batch_size)]


def _batch(ds, chunk, device):
    beats = torch.from_numpy(np.stack([np.asarray(ds.data[i][0], dtype=np.float32)
                                       for i in chunk])).to(device)
    rr = torch.from_numpy(np.stack([np.asarray(ds.data[i][1], dtype=np.float32)
                                    for i in chunk])).to(device)
    return beats, rr


@torch.no_grad()
def encode(model, ds, device, depths=U.LATENT_DEPTHS, batch_size=64, logits=False):
    """Representations of every record of `ds` at each of `depths`, in dataset order.

    Returns {depth: array (N, D)}, with "segment" a list of (S_i, D) arrays instead, plus
    "rr" (list of (S_i,) arrays), "y" (N,), and "logits" (N, K) if asked for (the model's own
    end-to-end output, from the same pass).
    """
    model.eval()
    n = len(ds)
    out = {d: [None] * n for d in depths}
    lg = [None] * n
    todo = list(reversed(ordered_batches(ds, batch_size)))
    while todo:
        chunk = todo.pop()
        try:
            beats, rr = _batch(ds, chunk, device)
            seg, _ = model._segment_encode(beats)
            seq, _ = model._sequence_encode(seg, rr)
            pen = F.relu(model.fc(seq))
        except torch.OutOfMemoryError:
            # A wide model on a batch of long records can exceed the memory cap: halve the
            # batch. (Batches that fit are run exactly as train.py batches them.)
            if len(chunk) == 1:
                raise
            beats = rr = seg = seq = pen = None
            torch.cuda.empty_cache()
            half = len(chunk) // 2
            todo += [chunk[half:], chunk[:half]]
            continue
        got = {"segment": seg, "sequence": seq, "penultimate": pen}
        for d in depths:
            h = got[d].cpu().numpy()
            for pos, i in enumerate(chunk):
                out[d][i] = h[pos]
        if logits:
            z = model.classify_head(pen).cpu().numpy()
            for pos, i in enumerate(chunk):
                lg[i] = z[pos]
    res = {d: (out[d] if d in PER_BEAT else np.stack(out[d])) for d in depths}
    res["rr"] = [np.asarray(r[1], dtype=np.float32) for r in ds.data]
    res["y"] = np.array([int(r[2]) for r in ds.data])
    if logits:
        res["logits"] = np.stack(lg)
    return res


@torch.no_grad()
def forward_from(model, reps, depth, device, rr=None, batch_size=256):
    """Logits from representations at `depth`: (N, D) arrays at L3/L4; at L2 a list of (S_i, D)
    arrays with `rr` the matching list of (S_i,) arrays. Dropout is off (eval mode)."""
    model.eval()
    if depth not in PER_BEAT:
        x = torch.as_tensor(np.asarray(reps, dtype=np.float32))
        return np.concatenate([
            model.forward_from(x[s:s + batch_size].to(device), depth=depth).cpu().numpy()
            for s in range(0, len(x), batch_size)])
    by_len = {}
    for i, h in enumerate(reps):
        by_len.setdefault(len(h), []).append(i)
    out = [None] * len(reps)
    for idxs in by_len.values():
        for s in range(0, len(idxs), batch_size):
            chunk = idxs[s:s + batch_size]
            h = torch.from_numpy(np.stack([reps[i] for i in chunk]).astype(np.float32)).to(device)
            r = torch.from_numpy(np.stack([rr[i] for i in chunk]).astype(np.float32)).to(device)
            z = model.forward_from(h, depth="segment", rr=r).cpu().numpy()
            for pos, i in enumerate(chunk):
                out[i] = z[pos]
    return np.stack(out)


CACHE = os.path.join(U.REPO, "analysis", "mechanisms", "cache")


def save_npz(path, **arrays):
    """Write a cache file under a temporary name and rename it, so a second script running at
    the same time never reads a half-written file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def cached_reps(ds_name, seed, model_path, part, device, keep=True):
    """Record-level representations of one model on one fold ("train", "val", "test"), cached
    in analysis/mechanisms/cache/: "summary" (the L2 beat summary, mean and std over beats,
    which is what the L2 neighbour search uses), "sequence" (L3), "penultimate" (L4), "logits",
    "y". Per-beat L2 sequences are not cached (too large); use `encode` for those."""
    name = os.path.splitext(os.path.basename(model_path))[0]
    path = os.path.join(CACHE, ds_name, f"{name}__{part}.npz")
    if os.path.exists(path):
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    idx = U.load_split(ds_name, seed)[("train", "val", "test").index(part)]
    model = load_model(model_path, device)
    r = encode(model, dataset(ds_name, idx), device, logits=True)
    out = {"summary": np.stack([segment_summary(h) for h in r["segment"]]).astype(np.float32),
           "sequence": r["sequence"], "penultimate": r["penultimate"], "logits": r["logits"],
           "y": r["y"]}
    del model, r
    torch.cuda.empty_cache()
    if keep:
        save_npz(path, **out)
    return out


# --- synthetic samples -------------------------------------------------------------------

def blend(reps, depth, a, b, lam, rr=None):
    """The synthetic samples a log describes, rebuilt from `reps` (training fold, dataset
    order): parent_a + lam * (parent_b - parent_a), truncated to the shorter parent at L2,
    exactly as resamplers/latent_smote.py and online_smote.py do. Returns the samples (and
    their RR lists at L2)."""
    if depth not in PER_BEAT:
        lam = np.asarray(lam, dtype=np.float32)[:, None]
        return (reps[a] + lam * (reps[b] - reps[a])).astype(np.float32)
    syn, syn_rr = [], []
    for i, j, l in zip(a, b, lam):
        s = min(len(reps[i]), len(reps[j]))
        l = np.float32(l)
        syn.append((reps[i][:s] + l * (reps[j][:s] - reps[i][:s])).astype(np.float32))
        syn_rr.append((rr[i][:s] + l * (rr[j][:s] - rr[i][:s])).astype(np.float32))
    return syn, syn_rr


def resynthesize_offline(train_reps, depth, seed, q, k=5, alpha=1.0):
    """Rerun the two-stage synthesis on training-fold representations; returns the parents
    rows (cls, parent_a, parent_b, lam) the resampler produced, in its order."""
    parents = []
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        if depth in PER_BEAT:
            records = list(zip(train_reps["segment"], train_reps["rr"], train_reps["y"].tolist()))
            smote_latent_segments(records, k_neighbors=k, q=q, random_state=seed, alpha=alpha,
                                  parents=parents)
        else:
            smote_latent(train_reps[depth], train_reps["y"], k_neighbors=k, q=q,
                         random_state=seed, alpha=alpha, parents=parents)
    rows = np.array(parents, dtype=np.float64).reshape(-1, 4)
    return {"cls": rows[:, 0].astype(np.int64), "parent_a": rows[:, 1].astype(np.int64),
            "parent_b": rows[:, 2].astype(np.int64), "lam": rows[:, 3].astype(np.float32)}


def search_space(train_reps, depth, seed, pca_components=32):
    """The neighbour-search features of every training record, per class, as both strategies
    build them: shared standardize + PCA basis on the whole fold (the beat summary at L2),
    plus the within-class-standardized rhythm block at L2. Returns ({cls: member positions},
    {cls: features}, scaler, pca)."""
    y = train_reps["y"]
    if depth in PER_BEAT:
        base = np.stack([segment_summary(h) for h in train_reps["segment"]])
    else:
        base = train_reps[depth]
    scaler, pca = fit_search_basis(base, pca_components, seed)
    members, feats = {}, {}
    for c in np.unique(y):
        m = np.where(y == c)[0]
        members[int(c)] = m
        if depth in PER_BEAT:
            feats[int(c)] = segment_search_feats(base[m], [train_reps["rr"][i] for i in m],
                                                 scaler, pca)
        else:
            feats[int(c)] = pca.transform(scaler.transform(base[m]))
    return members, feats, scaler, pca


def neighbour_sets(members, feats, k=5):
    """{record position: set of its k nearest same-class neighbours (positions)}."""
    out = {}
    for c, m in members.items():
        if len(m) < 2:
            continue
        nb = _neighbours(feats[c], min(k, len(m) - 1))[:, 1:]
        for row, i in enumerate(m):
            out[int(i)] = set(m[nb[row]].tolist())
    return out
