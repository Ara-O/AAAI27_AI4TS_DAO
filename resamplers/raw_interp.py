"""Level-1 raw-signal interpolation: blend two raw ECGs, then re-segment the blend.

Naive baseline for smote_depth1: same targets, same neighbour graph, but the convex
combination is taken on the raw (n_leads, n_samples) signal instead of the extracted beats.
"""
import numpy as np

from data.utils.r_peak_processing import extract_beats_multi_lead
from resamplers.smote import _class_neighbour_index, _target_counts

MAX_ATTEMPTS = 10  # blend attempts allowed per synthetic record


def interp_depth1_raw(records, raw_signals, k_neighbors=5, q=0.5, random_state=42, alpha=1.0):
    """`records` is [(beats, rr, label), ...]; `raw_signals` is the index-aligned list of
    denoised raw ECGs. Returns records + synthetic records."""
    rng = np.random.default_rng(random_state)

    by_class = {}
    for idx, (beats, rr, label) in enumerate(records):
        by_class.setdefault(label, []).append((idx, beats, rr))
    targets = _target_counts({c: len(e) for c, e in by_class.items()}, q)

    synthetic = []
    for cls, entries in by_class.items():
        n_needed = targets[cls] - len(entries)
        if n_needed <= 0 or len(entries) < 2:
            continue

        indices, k_eff = _class_neighbour_index([(b, r) for _, b, r in entries],
                                                k_neighbors=k_neighbors,
                                                random_state=random_state)

        made = 0
        for _ in range(n_needed * MAX_ATTEMPTS):
            if made == n_needed:
                break
            i = int(rng.integers(0, len(entries)))
            j = int(indices[i, rng.integers(1, k_eff + 1)])
            lam = rng.beta(alpha, alpha)

            A = raw_signals[entries[i][0]]
            B = raw_signals[entries[j][0]]
            L = min(A.shape[1], B.shape[1])
            blend = A[:, :L] + lam * (B[:, :L] - A[:, :L])

            try:
                beats, rr = extract_beats_multi_lead(blend, fs=500, pre_samples=99,
                                                     post_samples=201)
            except ValueError:
                continue
            if beats is not None:
                synthetic.append((beats, rr, cls))
                made += 1

        print(f"[raw-interp] Class {cls}: {len(entries)} -> {len(entries) + made} "
              f"(target {targets[cls]})")

    return records + synthetic
