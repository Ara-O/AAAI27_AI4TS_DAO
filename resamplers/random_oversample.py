"""Random oversampling: fill the class deficit by DUPLICATING real minority records.

The ancestor of SMOTE, and the control that says how much of SMOTE's benefit comes from the
extra minority mass at all versus from the synthetic *interpolation*. It targets exactly the
same per-class counts as the SMOTE arms (`_target_counts`, same `--smote_q` power law) and
draws with `replacement` from a class's own pool, so the only thing that differs from
`resamplers.smote` / `resamplers.latent_smote` at a given level is copies-instead-of-blends.

No kNN graph and no PCA: there is nothing to interpolate, so there is nothing to search. No
`--smote_alpha` either -- it weights a convex combination that this arm never takes.

Three entry points, one per resampling level, named to mirror the synthesis functions they
stand in for:

    oversample_depth1           <- smote_depth1            (L1 raw beats)
    oversample_latent_segments  <- smote_latent_segments   (L2 segment embeddings)
    oversample_latent           <- smote_latent            (L3/L4 sequence/penultimate)

Each is seeded by `random_state` so a given seed reproduces the same duplicate draw.
"""

import numpy as np

from resamplers.smote import _target_counts


def _draw_duplicates(recs, n_needed, rng):
    """Indices into `recs` for `n_needed` duplicates, drawn with replacement.

    Sampling with replacement is what makes this random oversampling rather than a
    deterministic tiling: with the class pool exhausted it simply repeats, which is the
    point -- the same record can be seen many times in an epoch.
    """
    return rng.integers(0, len(recs), size=n_needed)


def oversample_depth1(records, q=0.5, random_state=42):
    """Duplicate L1 records to the q-target counts.

    `records` is [(beats, rr, label), ...]. Returns `records + duplicates`; each appended
    tuple is the *same* object as its source (beats/rr are read-only downstream), so a
    duplicate costs no extra memory beyond the list entry.
    """
    rng = np.random.default_rng(random_state)

    class_records = {}
    for beats, rr, label in records:
        class_records.setdefault(int(label), []).append((beats, rr))

    class_sizes = {cls: len(recs) for cls, recs in class_records.items()}
    targets = _target_counts(class_sizes, q)

    duplicates = []
    for cls, recs in class_records.items():
        n_needed = targets[cls] - len(recs)
        if n_needed <= 0:
            print(f"[random-oversample] Class {cls}: {len(recs)} records, no oversampling needed")
            continue

        idx = _draw_duplicates(recs, n_needed, rng)
        for k in idx:
            beats, rr = recs[int(k)]
            duplicates.append((beats, rr, cls))

        print(f"[random-oversample] Class {cls}: {len(recs)} -> {targets[cls]} "
              f"records (+{n_needed} duplicates)")

    return list(records) + duplicates


def oversample_latent_segments(records, q=0.5, random_state=42):
    """Duplicate L2 segment-level records to the q-target counts.

    `records` is [(h, rr, label), ...] where h is a record's beat-embedding stack, matching
    `smote_latent_segments`'s recordwise interface so it is a drop-in at --depth segment.
    """
    rng = np.random.default_rng(random_state)

    class_records = {}
    for h, rr, label in records:
        class_records.setdefault(int(label), []).append((h, rr))

    class_sizes = {cls: len(recs) for cls, recs in class_records.items()}
    targets = _target_counts(class_sizes, q)

    duplicates = []
    for cls, recs in class_records.items():
        n_needed = targets[cls] - len(recs)
        if n_needed <= 0:
            print(f"[random-oversample] Class {cls}: {len(recs)} records, no oversampling needed")
            continue

        idx = _draw_duplicates(recs, n_needed, rng)
        for k in idx:
            h, rr = recs[int(k)]
            duplicates.append((h, rr, cls))

        print(f"[random-oversample] Class {cls}: {len(recs)} -> {targets[cls]} "
              f"records (+{n_needed} duplicates)")

    return list(records) + duplicates


def oversample_latent(features, labels, q=0.5, random_state=42):
    """Duplicate L3/L4 record vectors to the q-target counts.

    `features` is (N, D) and `labels` (N,); returns the augmented (features, labels), matching
    `smote_latent`'s signature so it is a drop-in at --depth sequence/penultimate.
    """
    rng = np.random.default_rng(random_state)
    features = np.asarray(features)
    labels = np.asarray(labels)

    class_sizes = {int(c): int((labels == c).sum()) for c in np.unique(labels)}
    targets = _target_counts(class_sizes, q)

    new_feats, new_labels = [], []
    for cls, size in class_sizes.items():
        n_needed = targets[cls] - size
        if n_needed <= 0:
            continue

        pool = np.flatnonzero(labels == cls)
        idx = pool[rng.integers(0, len(pool), size=n_needed)]
        new_feats.append(features[idx])
        new_labels.append(np.full(n_needed, cls, dtype=labels.dtype))

        print(f"[random-oversample] Class {cls}: {size} -> {targets[cls]} records "
              f"(+{n_needed} duplicates)")

    if not new_feats:
        print("[random-oversample] No classes below target; nothing to oversample")
        return features, labels

    return (np.concatenate([features] + new_feats),
            np.concatenate([labels] + new_labels))
