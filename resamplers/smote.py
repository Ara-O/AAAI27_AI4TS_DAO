import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def _standardise(x, eps=1e-6):
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), eps)
    out = (x - mu) / sd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

def _neighbours(feats, k_eff):
    """(n, k_eff + 1) neighbour indices over `feats`: column 0 is each point itself and
    columns 1..k_eff its nearest OTHER points.

    NearestNeighbors returns a point first only when nothing ties with it, so with exact
    duplicates the point itself can land in a later column and be drawn as its own
    neighbour. Self is therefore removed by index rather than by dropping column 0.
    """
    nn = NearestNeighbors(n_neighbors=k_eff + 1, algorithm='brute', n_jobs=2)
    nn.fit(feats)
    _, idx = nn.kneighbors(feats)
    out = np.empty((len(idx), k_eff + 1), dtype=np.int64)
    out[:, 0] = np.arange(len(idx))
    for i, row in enumerate(idx):
        out[i, 1:] = row[row != i][:k_eff]
    return out

def smote_interpolate(X_flat, n_synthetic, k_neighbors, rng, search_feats=None, alpha=1.0,
                      return_parents=False):
    """Classic SMOTE interpolation over a single-class pool of flat vectors. With
    `return_parents`, also returns each synthetic sample's two parents (rows of X_flat) and
    its interpolation weight."""
    n_samples = len(X_flat)
    if n_samples < 2:
        raise ValueError(
            f"Cannot SMOTE with fewer than 2 samples (got {n_samples}). "
            "Class too small for synthesis."
        )

    # kNN: fit on real points; ask for k+1 neighbors because the first
    # neighbor of each point is itself.
    k_effective = min(k_neighbors, n_samples - 1)
    
    if k_effective < k_neighbors:
        print(
            f"[SMOTE warning] Reduced k from {k_neighbors} to {k_effective} "
            f"because class has only {n_samples} samples."
        )

    feats = X_flat if search_feats is None else search_feats
    indices = _neighbours(feats, k_effective)
    # nn = NearestNeighbors(n_neighbors=k_effective + 1, algorithm='brute', n_jobs=2)
    # nn.fit(X_flat)
    
    # For each sample/beat in X_flat, this calculates its k_effective + 1 neighbors, and we use the indices of the neighbors
    # so we can choose a random one and then interpolate
    # _, indices = nn.kneighbors(X_flat)

    # For each synthetic beat needed, pick a random real sample (source)
    source_idx = rng.integers(0, n_samples, size=n_synthetic)
    
    # Pick a random neighbor to choose for the random real sample chosen for each synthetic beat 
    neighbor_choice = rng.integers(1, k_effective + 1, size=n_synthetic)
    
    # For each synthetic beat needed, it now has a corresponding random source, and its random neighbor (source and dest)
    neighbor_idx = indices[source_idx, neighbor_choice]

    # Do the oversampling (interpolating). alpha < 1 gives a U-shaped prior (mostly
    # near-duplicates of one parent), alpha == 1 is uniform, alpha > 1 concentrates
    # mass near 0.5 (heavier blending).
    lambdas = rng.beta(alpha, alpha, size=(n_synthetic, 1)).astype(np.float32)
    synthetic = X_flat[source_idx] + lambdas * (X_flat[neighbor_idx] - X_flat[source_idx])

    if return_parents:
        return synthetic.astype(np.float32), source_idx, neighbor_idx, lambdas[:, 0]
    return synthetic.astype(np.float32)

def _target_counts(class_sizes, q):
    majority = max(class_sizes.values())
    targets = {}
    for cls, n in class_sizes.items():
        t = int(round(majority ** (1.0 - q) * n ** q))
        targets[cls] = max(t, n)          # never shrink
    return targets

def _class_neighbour_index(records, beat_shape=(300, 12), k_neighbors=5,
                           pca_components=32, random_state=42):
    """kNN graph over ONE class's records, in the L1 neighbour-search space.

    `records` is that class's list of (beats, rr) pairs. Returns (indices, k_eff) where
    `indices[i]` holds the k_eff nearest OTHER records to record i (self excluded -- the
    first neighbour NearestNeighbors returns for a point is the point itself).

    Shared by smote_depth1 (which then interpolates extracted beat tensors) and by
    resamplers.raw_interp (which interpolates the raw pre-segmentation signals of that same
    pair), so the two arms search provably identical neighbours and the only thing that
    differs between them is where the convex combination is taken. Pure: no RNG is drawn
    here, so sharing the graph cannot perturb either caller's draw stream.
    """
    samples_per_beat, n_leads = beat_shape
    flat_dim = samples_per_beat * n_leads

    # Morphology block: flattened mean beat AND per-sample std across beats,
    # capturing both waveform shape and within-record variability (N, 7200).
    morph = np.stack([
        np.concatenate([beats.mean(axis=0).reshape(flat_dim),
                        beats.std(axis=0).reshape(flat_dim)])
        for beats, _ in records
    ])

    # Standardise (mean and std live on different scales, else PCA is dominated by
    # the higher-variance block) then PCA-reduce.
    morph = StandardScaler().fit_transform(morph)
    n_comp = max(1, min(pca_components, len(records) - 1, morph.shape[1]))
    morph = PCA(n_components=n_comp, random_state=random_state).fit_transform(morph)

    # Rhythm block, appended AFTER the PCA. Inside 7200 morphology dims these
    # three would be discarded; here they're 3 of ~35, so the neighbour search
    # can actually see rhythm.
    #   mean_rr  separates tachycardia from bradycardia
    #   std_rr   separates irregular (AF) from regular rhythms
    #   log(S)   pairs records of similar length, since interpolation truncates
    #            to the shorter parent and truncation loss is a ratio
    rhythm = np.stack([[rr.mean(), rr.std(), np.log(max(len(rr), 1))]
                       for _, rr in records])
    rhythm = _standardise(rhythm)

    feats = np.concatenate([morph, rhythm], axis=1)

    k_eff = min(k_neighbors, len(records) - 1)

    # For each real record, this has the indices of its closest neighbors
    indices = _neighbours(feats, k_eff)
    return indices, k_eff

def smote_depth1(data_list, beat_shape=(300, 12), k_neighbors=5,
                 q=0.5, pca_components=32, random_state=42, alpha=1.0):
    rng = np.random.default_rng(random_state)

    class_records = {}
    for beats, rr, label in data_list:
        class_records.setdefault(label, []).append((beats, rr))

    class_sizes = {cls: len(recs) for cls, recs in class_records.items()}
    targets = _target_counts(class_sizes, q)
        
    synthetic_records = []
    for cls, records in class_records.items():
        n_needed = targets[cls] - len(records)
        if n_needed <= 0:
            print(f"[SMOTE] Class {cls}: {len(records)} records, no oversampling needed")
            continue
        if len(records) < 2:
            print(f"[SMOTE warning] Skipping class {cls}: need >=2 records for recordwise "
                  f"(got {len(records)}).")
            continue

        # The neighbour graph itself lives in a shared helper: resamplers.raw_interp
        # searches the SAME graph and only differs in what it interpolates.
        indices, k_eff = _class_neighbour_index(
            records, beat_shape=beat_shape, k_neighbors=k_neighbors,
            pca_components=pca_components, random_state=random_state)

        # For each synthetic record needed, choose a randomm source signal and a random dest signal from that records neighbors
        for _ in range(n_needed):
            i = int(rng.integers(0, len(records)))
            j = int(indices[i, rng.integers(1, k_eff + 1)])
            
            # Get the actual record's signal (no longer flattened, the flattening was just for the KNN similarity)
            P, rr_P = records[i]
            Q, rr_Q = records[j]

            # Truncate to the smallest number of beats, then do interpolation.
            # The same alpha is applied to the waveform and the RR intervals, so the
            # synthetic record is a true convex combination of its two parents.
            S = min(len(P), len(Q))
            lam = np.float32(rng.beta(alpha, alpha))
            syn = P[:S] + lam * (Q[:S] - P[:S])
            syn_rr = rr_P[:S] + lam * (rr_Q[:S] - rr_P[:S])
            synthetic_records.append((syn.astype(np.float32), syn_rr.astype(np.float32), cls))

        print(f"[SMOTE recordwise] Class {cls}: {len(records)} -> {targets[cls]} "
              f"records (+{n_needed} synthetic)")

    return data_list + synthetic_records

def apply_smote_depth1(data_list, k_neighbors=5, q=0.5, random_state=42, alpha=1.0):
    return smote_depth1(data_list, k_neighbors=k_neighbors, q=q,
                        random_state=random_state, alpha=alpha)