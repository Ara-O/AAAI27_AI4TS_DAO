import numpy as np
import torch
from collections import defaultdict

from resamplers.latent_smote import fit_search_basis, segment_search_feats, segment_summary
from resamplers.smote import _target_counts, _neighbours

ALPHA = 1.0
CAP = 4.0
PARENT_CAP = 1.0
SMOTE_K = 5
ENCODE_BATCH = 256
PER_BEAT_DEPTHS = ("segment", "state", "beat")


def synthesis_plan(class_counts, q):
    counts = np.asarray(class_counts, dtype=np.int64)

    # Classes with fewer than two records can't be interpolated (synthesis needs
    # two parents), so they're kept out of the plan entirely. Otherwise
    # _target_counts still hands them a positive target, their unfillable deficit
    # inflates `total` — diluting every other class's draw weight and inflating
    # `ratio` — and the budget spent chasing them is simply burned when the
    # >=2-parents filter drops them later.
    eligible = {c: int(n) for c, n in enumerate(counts) if n >= 2}
    deficits = np.zeros(len(counts), dtype=np.int64)
    if eligible:
        targets = _target_counts(eligible, q)
        for c, n in eligible.items():
            deficits[c] = max(0, targets[c] - n)

    total, n_real = int(deficits.sum()), int(counts.sum())
    if total == 0 or n_real == 0:
        return np.zeros(len(counts)), 0.0, deficits
    return deficits / total, total / n_real, deficits


class RecordPool:
    """Per-class index over the real training records.

    Hands back whole records at their own beat count — no length filtering, no
    truncation. Parents of mismatched length are trimmed to ``min(len(P), len(Q))``
    at interpolation time, exactly as the offline recordwise SMOTE
    (`_latent_recordwise`) does. Synthetic samples therefore inherit their own
    class's beat-count distribution rather than whatever the current batch holds.
    """

    def __init__(self, records, num_classes, random_state=0):
        # records: list of (beats (S, T, C), rr (S,), label) — the real train fold
        self.records = records
        self.rng = np.random.default_rng(random_state)
        self._by_class = {
            c: np.array([i for i, r in enumerate(records) if int(r[2]) == c],
                        dtype=np.int64)
            for c in range(num_classes)
        }

    def n_available(self, cls):
        """How many real records class `cls` has."""
        return int(len(self._by_class[cls]))

    def class_records(self, cls):
        """All (beats, rr) records of `cls`, in a stable order."""
        return [(self.records[i][0], self.records[i][1]) for i in self._by_class[cls]]


class OnlineOversampler:
    """Stateful per-epoch synthesizer: call `start_epoch()`, then `step()` per batch.

    Two moving parts:

    * A per-class **k-NN parent index** over the current latents, rebuilt at the
      start of every epoch — the encoder moves as it trains, so the index (its
      StandardScaler and PCA included) is refit, never cached. It searches the same
      space as the two-stage arms (resamplers.latent_smote): a standardize + PCA basis
      to ``min(32, n-1, dim)`` fitted across the whole training fold, on the
      ``concat(mean, std)`` beat summary plus the rhythm block at the "segment" tap and
      on the latent vectors at the "sequence" / "penultimate" taps. Brute-force k-NN
      with ``k_eff = min(smote_k, n_c-1)``, self excluded.

    * A per-class **debt ledger**: each batch a class accrues its quota share
      (`ratio * batch_size * weight`); whole units become synthetic samples and
      only what was actually produced is paid off, so a class with fewer than two
      real records (excluded from the index) carries its debt rather than losing
      the sample. Over an epoch the realized per-class totals converge on the
      offline SMOTE deficits.

    `step()` mirrors `smote_interpolate`: it draws a small set of source records
    for the class and blends each with one of its cached k-NN neighbours under its
    own Beta(alpha, alpha) lambda, reusing sources across several fakes to keep the
    extra encoder cost near ``parent_cap * batch_size``.
    """

    def __init__(self, records, class_counts, num_classes, depth,
                 q=0.5, alpha=ALPHA, smote_k=SMOTE_K, cap=CAP, parent_cap=PARENT_CAP,
                 encode_batch=ENCODE_BATCH, random_state=0, batchify=None, rhythm=None):
        self.weights, self.ratio, self.deficits = synthesis_plan(class_counts, q)
        self.num_classes = num_classes
        self.depth = depth
        # Taps whose latents are per-beat sequences: the ECG HAN's "segment", the PCG HAN's
        # "state" and "beat".
        self.per_beat = depth in PER_BEAT_DEPTHS
        # Records other than the ECG's (beats (S, T, C), rr (S,), label) bring their own
        # `batchify(recs) -> (x, second input)` for the encoder and `rhythm(second element)` for
        # the per-beat rhythm block (the PCG HAN: audio and frame bounds -> beat periods).
        self.batchify = batchify
        self.rhythm = rhythm
        self.alpha = float(alpha)
        self.smote_k = int(smote_k)
        self.cap = float(cap)
        self.parent_cap = float(parent_cap)
        self.encode_batch = int(encode_batch)
        self.rng = np.random.default_rng(random_state)
        self._pca_seed = int(random_state)
        self.pool = RecordPool(records, num_classes, random_state=random_state) if self.ratio > 0 else None

        self.debt = np.zeros(num_classes, dtype=np.float64)
        self.epoch = -1
        # One (epoch, class, parent_a, parent_b, lambda) row per synthetic sample, parents as
        # indices into `records`, so a sample can be rebuilt from a saved encoder later.
        self.parents = []
        self.made = np.zeros(num_classes, dtype=np.int64)     # realized this epoch
        self.requested = np.zeros(num_classes, dtype=np.int64)
        self._index = {}     # cls -> {"recs": [(beats, rr), ...], "nbrs": (n_c, k_eff)}

    @property
    def active(self):
        return self.ratio > 0

    def start_epoch(self, model, device):
        """Reset the epoch ledgers and rebuild the k-NN parent index over the
        current latents. The index is refit (scaler + PCA included), not cached,
        because the encoder — and therefore the latent space — has moved."""
        self.made[:] = 0
        self.requested[:] = 0
        self.epoch += 1
        if not self.active:
            return
        was_training = model.training
        model.eval()
        with torch.no_grad():
            self._build_index(model, device)
        model.train(was_training)

    def _owed(self, batch_size):
        """Accrue this batch's quota and return whole synthetic samples owed per class."""
        self.debt += self.ratio * batch_size * self.weights
        # Don't let unpayable debt run away and later dump a huge burst.
        self.debt = np.minimum(self.debt, max(2.0, self.cap * batch_size))

        k = np.floor(self.debt).astype(np.int64)
        total, budget = int(k.sum()), int(self.cap * batch_size)
        if total > budget and total > 0:
            k = np.floor(k * (budget / total)).astype(np.int64)   # rest stays as debt
        return k

    def _encode_flat(self, model, recs, device):
        """Encode a list of (beats, rr) records to `self.depth`, batched by beat
        count so every model pass is uniform-length, and further chunked to at
        most `self.encode_batch` records per forward pass. Without this second
        split, a class with many records sharing one beat count (the common case
        for `_build_index`, which encodes a class's *entire* record pool rather
        than a training-sized batch) gets shoved through the encoder in a single
        pass whose memory scales with that count — the more records share a
        length, the bigger the one-shot allocation, independent of anything the
        caller controls. Returns a list aligned to `recs`: at the "segment" tap
        each entry is (h_i (Si, D), rr_i (Si,)), at deeper taps (h_i (D,), None).
        Grad tracking follows the caller's context."""
        if self.batchify is not None:
            return self._encode_flat_batchify(model, recs, device)
        by_len = defaultdict(list)
        for i, (beats, _) in enumerate(recs):
            by_len[len(beats)].append(i)

        out = [None] * len(recs)

        def encode(chunk):
            beats_t = torch.from_numpy(
                np.stack([recs[i][0] for i in chunk]).astype(np.float32)).to(device)
            rr_t = torch.from_numpy(
                np.stack([recs[i][1] for i in chunk]).astype(np.float32)).to(device)
            h = model.encode_to(beats_t, rr_t, depth=self.depth)
            for pos, i in enumerate(chunk):
                out[i] = (h[pos], rr_t[pos] if self.depth == "segment" else None)

        for idxs in by_len.values():
            self._chunked(idxs, encode)
        return out

    def _chunked(self, idxs, encode):
        """Call `encode` on consecutive chunks of at most `self.encode_batch` indices. A chunk
        that runs the GPU out of memory is retried at half the size, and the smaller size is
        kept for the rest of the run: a big model (e.g. SPH with 1024-wide layers) can need
        more for one 256-record encoder pass than the card has left beside training. Chunks
        that fit are encoded exactly as before, so runs that never ran out are unchanged."""
        start = 0
        while start < len(idxs):
            chunk = idxs[start:start + self.encode_batch]
            try:
                encode(chunk)
            except torch.cuda.OutOfMemoryError:
                if self.encode_batch == 1:
                    raise
                torch.cuda.empty_cache()
                self.encode_batch = max(1, self.encode_batch // 2)
                print(f"[online/{self.depth}] encoder pass ran out of GPU memory at "
                      f"{len(chunk)} records; encoding {self.encode_batch} at a time from now on",
                      flush=True)
                continue
            start += len(chunk)

    def _encode_flat_batchify(self, model, recs, device):
        """`_encode_flat` for records that bring their own `batchify`: grouped by beat count
        (the length of each record's second element), the rhythm returned at the per-beat
        taps coming from `rhythm`."""
        by_len = defaultdict(list)
        for i, (_, second) in enumerate(recs):
            by_len[len(second)].append(i)

        out = [None] * len(recs)

        def encode(chunk):
            x_t, second_t = self.batchify([recs[i] for i in chunk])
            x_t, second_t = x_t.to(device), second_t.to(device)
            h = model.encode_to(x_t, second_t, depth=self.depth)
            rhythm_t = self.rhythm(second_t).float() if self.per_beat else None
            for pos, i in enumerate(chunk):
                out[i] = (h[pos], rhythm_t[pos] if self.per_beat else None)

        for idxs in by_len.values():
            self._chunked(idxs, encode)
        return out

    def _build_index(self, model, device):
        """Fit each nonzero-deficit class's k-NN parent graph over the current latents.

        The search basis is fitted across the whole training fold, as the two-stage arms
        fit theirs, so every class is encoded — one class at a time, keeping only its
        search vectors, to bound peak memory."""
        self._index = {}
        vecs, rrs = {}, {}
        for c in range(self.num_classes):
            recs = self.pool.class_records(c)
            if not recs:
                continue
            lat = self._encode_flat(model, recs, device)
            if self.per_beat:
                vecs[c] = np.stack([segment_summary(h.cpu().numpy()) for h, _ in lat])
                rrs[c] = [rr for _, rr in recs] if self.rhythm is None else                     [np.asarray(self.rhythm(rr), dtype=np.float32) for _, rr in recs]
            else:
                vecs[c] = np.stack([h.cpu().numpy() for h, _ in lat])
            del lat

        scaler, pca = fit_search_basis(np.concatenate(list(vecs.values())),
                                       random_state=self._pca_seed)
        for c, v in vecs.items():
            if self.deficits[c] <= 0 or len(v) < 2:
                continue
            if self.per_beat:
                feats = segment_search_feats(v, rrs[c], scaler, pca)
            else:
                feats = pca.transform(scaler.transform(v))
            k_eff = min(self.smote_k, len(v) - 1)
            self._index[c] = {"recs": self.pool.class_records(c),
                              "nbrs": _neighbours(feats, k_eff)[:, 1:]}

    def step(self, model, batch_size, device):
        """Synthesize this batch's extra samples as beat-count-homogeneous groups.

        Returns a list of (h_syn, rr_syn, y_syn):
          - "segment" tap: one entry per distinct post-truncation beat count L;
            h_syn is (n, L, D) with grad attached (so the encoder trains on the
            synthetic manifold mixup too), rr_syn is (n, L) detached (RR is data,
            not a learned representation), y_syn is (n,).
          - deeper taps: a single entry; h_syn is (n, D) with grad, rr_syn None.
        Empty list when nothing is owed or no indexed class can be synthesized.
        """
        if not self.active:
            return []

        k = self._owed(batch_size)
        if k.sum() == 0:
            return []
        self.requested += k

        # Distinct-record budget per class: aim for two parents per fake, capped so
        # the total encoder cost stays near parent_cap x batch_size (a soft cap —
        # the floor of 2 per class wins when many classes synthesize at once).
        budget = max(2, int(self.parent_cap * batch_size))
        wants = {int(c): min(2 * int(n), self.pool.n_available(int(c)))
                 for c, n in enumerate(k) if n > 0 and int(c) in self._index}
        wants = {c: w for c, w in wants.items() if w >= 2}
        if not wants:
            return []
        total = sum(wants.values())
        if total > budget:
            wants = {c: max(2, int(w * budget / total)) for c, w in wants.items()}

        # Plan (source, neighbour, lambda) triples per class. Draw fewer distinct
        # sources than fakes and let each source spawn several fakes via different
        # cached neighbours and different lambda — how smote_interpolate reuses
        # sources offline — so `used` stays within `wants[c]`.
        plan, need = {}, {}
        for c, b in wants.items():
            nbrs = self._index[c]["nbrs"]
            n_c, k_eff = nbrs.shape
            n_fake = int(k[c])

            n_src = int(np.clip(b // 4, 2, min(n_fake, n_c)))
            per_src = int(np.clip((b - n_src) // n_src, 1, k_eff))

            srcs = self.rng.choice(n_c, size=n_src, replace=False)
            triples, used = [], set()
            for s_i, s in enumerate(srcs):
                s = int(s)
                nb = [int(x) for x in nbrs[s, self.rng.choice(k_eff, size=per_src, replace=False)]]
                used.add(s)
                used.update(nb)
                n_here = n_fake // n_src + (1 if s_i < n_fake % n_src else 0)
                for _ in range(n_here):
                    triples.append((s, int(self.rng.choice(nb)),
                                    float(self.rng.beta(self.alpha, self.alpha))))
            plan[c] = triples
            need[c] = sorted(used)

        # Encode every needed record once, with grad, grouped by beat count.
        flat, locate = [], {}
        for c, idxs in need.items():
            recs = self._index[c]["recs"]
            for li in idxs:
                locate[(c, li)] = len(flat)
                flat.append(recs[li])
        enc = self._encode_flat(model, flat, device)

        # Interpolate each planned pair; bucket by post-truncation beat count.
        groups = defaultdict(lambda: {"h": [], "rr": [], "y": []})
        for c, triples in plan.items():
            pool_idx = self.pool._by_class[c]
            for s_li, n_li, lam in triples:
                self.parents.append((self.epoch, c, int(pool_idx[s_li]), int(pool_idx[n_li]), lam))
                ha, ra = enc[locate[(c, s_li)]]
                hb, rb = enc[locate[(c, n_li)]]
                if self.per_beat:
                    # Mismatched parents: truncate both to the shorter, exactly as
                    # _latent_recordwise does offline. RR takes the same lambda, so
                    # the synthetic sequence stays a convex combination of its parents.
                    L = min(ha.shape[0], hb.shape[0])
                    g = groups[int(L)]
                    g["h"].append(ha[:L] + lam * (hb[:L] - ha[:L]))
                    g["rr"].append((ra[:L] + lam * (rb[:L] - ra[:L])).detach())
                else:
                    g = groups["flat"]
                    g["h"].append(ha + lam * (hb - ha))
                g["y"].append(c)

            self.made[c] += len(triples)
            self.debt[c] -= len(triples)        # pay off only what was actually made

        out = []
        for g in groups.values():
            out.append((torch.stack(g["h"]),
                        torch.stack(g["rr"]) if g["rr"] else None,
                        torch.tensor(g["y"], dtype=torch.long, device=device)))
        return out

    def report(self):
        """One-line-per-class summary of what the epoch actually synthesized."""
        if not self.active:
            return "[online] data already meets the target; no synthesis"
        lines = [f"[online/{self.depth}] synthesized per class this epoch "
                 f"(made / requested / epoch target):"]
        for c in range(self.num_classes):
            if self.deficits[c] == 0 and self.made[c] == 0:
                continue
            short = "" if self.made[c] >= self.requested[c] else "  [short: fewer than 2 real records to interpolate]"
            lines.append(f"    class {c}: {self.made[c]} / {self.requested[c]} / "
                         f"{self.deficits[c]}{short}")
        return "\n".join(lines)