"""Patient-stratified folds, and the index files that pin them across runs.

Positions index the record list after extraction, so a file only means something for the
exact records it was built from. Each file stores a fingerprint of the labels and patient ids
and `load_split` refuses a mismatch: silently reusing indices on a reordered dataset would put
another seed's training records in the test fold.
"""
import hashlib
import os

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def compute_split(labels, groups, seed):
    """Roughly 80/10/10 train/val/test positions; a patient lands in exactly one fold."""
    indices = np.arange(len(labels))

    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    trainval_pos, test_pos = next(sgkf.split(indices, labels, groups=groups))
    trainval_idx, test_idx = indices[trainval_pos], indices[test_pos]

    sgkf2 = StratifiedGroupKFold(n_splits=9, shuffle=True, random_state=seed + 1000)
    train_pos, val_pos = next(
        sgkf2.split(trainval_idx, labels[trainval_idx], groups=groups[trainval_idx])
    )
    return trainval_idx[train_pos], trainval_idx[val_pos], test_idx


def dataset_fingerprint(labels, groups):
    h = hashlib.sha1()
    h.update(np.asarray(labels, dtype=np.int64).tobytes())
    h.update("\n".join(str(g) for g in groups).encode())
    return h.hexdigest()


def split_path(split_dir, dataset, seed):
    return os.path.join(split_dir, f"{dataset}_seed{seed}.npz")


def save_split(path, labels, groups, train_idx, val_idx, test_idx):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
             fingerprint=dataset_fingerprint(labels, groups))


def load_split(path, labels, groups):
    if not os.path.exists(path):
        raise SystemExit(f"[splits] no split file at {path}; "
                         "run tools/make_splits.py first.")
    with np.load(path) as f:
        stored = str(f["fingerprint"])
        train_idx, val_idx, test_idx = f["train_idx"], f["val_idx"], f["test_idx"]
    current = dataset_fingerprint(labels, groups)
    if stored != current:
        raise SystemExit(f"[splits] {path} was built for different records "
                         f"({stored[:12]} vs {current[:12]}). Refusing to reuse its indices.")
    return train_idx, val_idx, test_idx
