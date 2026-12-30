from torch.utils.data import Sampler
from typing import List, Optional
from collections import defaultdict
import numpy as np
import random
import math

class LengthBucketBatchSampler(Sampler):
    def __init__(self,
                 lengths: List[int],
                 batch_size: int,
                 drop_last: bool = False):
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.drop_last = drop_last

        # Build mapping num_of_beats -> list of indices
        self._buckets = defaultdict(list)
        for idx, length in enumerate(self.lengths):
            key = int(length)
            self._buckets[key].append(idx)

        # Convert the number of beats to list
        self.bucket_keys = list(self._buckets.keys())


    def __iter__(self):
      # For each epoch, build batches from buckets.
        batches = []
        for key in self.bucket_keys:
                idxs = list(self._buckets[key])
                if len(idxs) < self.batch_size and self.drop_last:
                    # skip this bucket if a full batch can't be made from it
                    continue

                random.shuffle(idxs)

                # chunk into batches
                for i in range(0, len(idxs), self.batch_size):
                    batch = idxs[i:i + self.batch_size]
                    if len(batch) < self.batch_size and self.drop_last:
                        continue
                    batches.append(batch)

        random.shuffle(batches)

        for batch in batches:
            yield batch
            
    def __len__(self):
        total = 0
        for key in self.bucket_keys:
            n = len(self._buckets[key])
            if n < self.batch_size and self.drop_last:
                continue
            if self.drop_last:
                total += n // self.batch_size
            else:
                total += math.ceil(n / self.batch_size)
        return total

class ClassBalancedBatchSampler(Sampler):
    """Length-homogeneous batches drawn class-balanced, in the same q power law as the
    resampling arms.

    A flat `WeightedRandomSampler` cannot be used here: `collate_by_num_beats` stacks beats
    into one tensor, so every record in a batch must share a beat count. This sampler keeps
    that invariant and still balances classes by allocating each class's target count across
    beat-length buckets.

    For each class c with target `t_c`, the class's records are spread over the length
    buckets; `t_c` is split across those buckets with a multinomial in proportion to where
    the class's records actually sit (`rng.multinomial` sums to exactly `t_c`). Within a
    bucket, the per-class draws are taken with replacement, pooled, shuffled, and chunked
    into batches -- so every batch is single-length and the epoch's per-class totals are
    exactly `t_c`.

    Drawing with replacement is what makes this *sampling* rather than duplication: the
    training set is not grown, the same real record can be seen several times in an epoch,
    and the number of gradient steps matches the resampling arms' target set size.

    The RNG is seeded once in `__init__` and advanced per `__iter__`, so a given seed
    reproduces a whole run while successive epochs see different draws.
    """

    def __init__(self, labels, lengths, targets, batch_size, seed=0):
        self.labels = [int(l) for l in labels]
        self.lengths = [int(l) for l in lengths]
        self.targets = dict(targets)            # {class: int}
        self.batch_size = int(batch_size)
        self._rng = np.random.default_rng(seed)

        # length bucket -> class -> [dataset indices]
        self._cells = defaultdict(lambda: defaultdict(list))
        for idx, (lab, L) in enumerate(zip(self.labels, self.lengths)):
            self._cells[L][lab].append(idx)
        self._buckets = sorted(self._cells.keys())

    def _allocation(self):
        """{class: ndarray over self._buckets} integer draws, each class summing to its
        target."""
        alloc = {}
        for c, t in self.targets.items():
            if t <= 0:
                continue
            sizes = np.array([len(self._cells[L].get(c, ())) for L in self._buckets],
                             dtype=np.float64)
            total = sizes.sum()
            if total <= 0:
                continue
            alloc[c] = self._rng.multinomial(int(t), sizes / total)
        return alloc

    def __iter__(self):
        alloc = self._allocation()
        batches = []
        for bi, L in enumerate(self._buckets):
            idxs = []
            for c, counts in alloc.items():
                k = int(counts[bi])
                if k == 0:
                    continue
                cell = self._cells[L][c]
                for j in self._rng.integers(0, len(cell), size=k):
                    idxs.append(cell[int(j)])
            self._rng.shuffle(idxs)
            for i in range(0, len(idxs), self.batch_size):
                batches.append(idxs[i:i + self.batch_size])
        self._rng.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self):
        # Expected batches per bucket from the *deterministic* per-class split (the actual
        # draw is stochastic). Used only for the progress bar; iteration yields the truth.
        total = 0
        for L in self._buckets:
            n = 0.0
            for c, t in self.targets.items():
                if t <= 0:
                    continue
                sizes = [len(self._cells[L2].get(c, ())) for L2 in self._buckets]
                s = sum(sizes)
                if s > 0:
                    n += t * len(self._cells[L].get(c, ())) / s
            total += math.ceil(n / self.batch_size)
        return total
