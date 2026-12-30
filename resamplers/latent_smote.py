import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from resamplers.smote import _target_counts, smote_interpolate, _standardise, _neighbours


# --- neighbour-search space, shared with the on-the-fly arms (resamplers.online_smote) ---

def fit_search_basis(X, pca_components=32, random_state=42):
    """Standardize + PCA basis fitted across the whole training fold, every class included.
    Each class's neighbour search is then run in this shared space."""
    scaler = StandardScaler().fit(X)
    n_comp = max(1, min(pca_components, len(X) - 1, X.shape[1]))
    pca = PCA(n_components=n_comp, random_state=random_state).fit(scaler.transform(X))
    return scaler, pca


def segment_summary(h):
    """One record's (S, D) beat embeddings summarized as mean and std over the beat axis."""
    return np.concatenate([h.mean(axis=0), h.std(axis=0)])


def segment_search_feats(summaries, rrs, scaler, pca):
    """L2 search features for one class: the morphology summaries projected into the shared
    basis, plus the rhythm block (mean RR, RR std, log beat count) standardized within the
    class and appended after the PCA, as at L1."""
    morph = pca.transform(scaler.transform(summaries))
    rhythm = np.stack([[rr.mean(), rr.std(), np.log(max(len(rr), 1))] for rr in rrs])
    rhythm = _standardise(rhythm)
    return np.concatenate([morph, rhythm], axis=1)


def smote_latent(features, labels, k_neighbors=5, q=0.5, pca_components=32,
                 random_state=42, alpha=1.0, parents=None):
    """L3/L4 SMOTE. If `parents` is a list, one (class, parent_a, parent_b, lambda) row is
    appended to it per synthetic sample, parents as row indices into `features`."""
    rng = np.random.default_rng(random_state)
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels)

    class_sizes = {int(c): int((labels == c).sum()) for c in np.unique(labels)}
    targets = _target_counts(class_sizes, q)

    scaler, pca = fit_search_basis(features, pca_components, random_state)

    new_feats, new_labels = [], []
    for cls, size in class_sizes.items():
        n_needed = targets[cls] - size
        if n_needed <= 0:
            continue
        try:
            members = np.where(labels == cls)[0]
            X = features[members]
            search = pca.transform(scaler.transform(X))

            syn, a, b, lam = smote_interpolate(X, n_needed, k_neighbors, rng, search_feats=search,
                                               alpha=alpha, return_parents=True)
            if parents is not None:
                parents += zip([cls] * n_needed, members[a], members[b], lam)
            # syn = smote_interpolate(features[labels == cls], n_needed, k_neighbors, rng)
        except ValueError as e:
            print(f"[latent-SMOTE warning] Skipping class {cls}: {e}")
            continue
        new_feats.append(syn)
        new_labels.append(np.full(n_needed, cls, dtype=labels.dtype))
        print(f"[latent-SMOTE] Class {cls}: {size} -> {targets[cls]} records "
              f"(+{n_needed} synthetic)")

    if not new_feats:
        print("[latent-SMOTE] No classes below target; nothing to oversample")
        return features, labels

    return (np.concatenate([features] + new_feats).astype(np.float32),
            np.concatenate([labels] + new_labels))


def smote_latent_segments(records, k_neighbors=5, q=0.5,
                          pca_components=32, random_state=42, alpha=1.0, parents=None):
    """L2 recordwise SMOTE. If `parents` is a list, one (class, parent_a, parent_b, lambda) row
    is appended to it per synthetic record, parents as indices into `records`."""
    rng = np.random.default_rng(random_state)

    class_records, class_members = {}, {}

    # Loop through the records, and for each label, have a dict with label: [list of records that fall under that label/class]
    for i, (h, rr, label) in enumerate(records):
        class_records.setdefault(int(label), []).append((h, rr))
        class_members.setdefault(int(label), []).append(i)

    # Create a dict of {class: number of records in that class}
    class_sizes = {cls: len(recs) for cls, recs in class_records.items()}

    targets = _target_counts(class_sizes, q)


    all_summaries = np.stack([segment_summary(h) for h, _, _ in records])
    scaler, pca = fit_search_basis(all_summaries, pca_components, random_state)

    return records + _latent_recordwise(class_records, class_sizes, targets,
                                    k_neighbors, scaler, pca, random_state, rng, alpha,
                                    class_members, parents)


def _latent_recordwise(class_records, class_sizes, targets, k_neighbors,
                       scaler, pca, random_state, rng, alpha=1.0,
                       class_members=None, parents=None):
    synthetic = []
    for cls, recs in class_records.items():
        n_needed = targets[cls] - len(recs)
        if n_needed <= 0:
            print(f"[latent-segment] Class {cls}: {len(recs)} records, no oversampling needed")
            continue
        if len(recs) < 2:
            print(f"[latent-segment warning] Skipping class {cls}: need >=2 records "
                  f"for recordwise (got {len(recs)}).")
            continue

        # Morphology block projected into the shared basis fitted across all records
        # (see smote_latent_segments), plus the rhythm block.
        feats = segment_search_feats(np.stack([segment_summary(h) for h, _ in recs]),
                                     [rr for _, rr in recs], scaler, pca)

        k_eff = min(k_neighbors, len(recs) - 1)
        indices = _neighbours(feats, k_eff)

        for _ in range(n_needed):
            i = int(rng.integers(0, len(recs)))
            j = int(indices[i, rng.integers(1, k_eff + 1)])
            P, rr_P = recs[i]
            Q, rr_Q = recs[j]

            # Truncate to the shorter sequence, then interpolate index-aligned. The same
            # alpha drives the embeddings and the RR intervals.
            S = min(len(P), len(Q))
            lam = np.float32(rng.beta(alpha, alpha))
            syn = P[:S] + lam * (Q[:S] - P[:S])
            syn_rr = rr_P[:S] + lam * (rr_Q[:S] - rr_P[:S])
            synthetic.append((syn.astype(np.float32), syn_rr.astype(np.float32), cls))
            if parents is not None:
                parents.append((cls, class_members[cls][i], class_members[cls][j], float(lam)))

        print(f"[latent-segment recordwise] Class {cls}: {len(recs)} -> {targets[cls]} "
              f"records (+{n_needed} synthetic)")
    return synthetic