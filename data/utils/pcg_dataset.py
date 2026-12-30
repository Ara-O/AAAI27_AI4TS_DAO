"""PCG records for models/han_pcg.py: audio plus the beat boundaries a segmentation gives it.

The data cache (tools/build_cache.py --dataset circor) holds every recording's audio once and,
per split seed, the beats that seed's segmenter found. `records_for_seed` turns those into
(audio, bounds, label) records, the PCG counterpart of the ECG's (beats, rr, label):

  audio:  (L,) float32 at FS, cut from the first beat's S1 onset to the last beat's end
  bounds: (S, 5) int64 frame indices at FRAME_HZ, relative to the start of `audio`, of each
          beat's S1 onset, S1 end, systole end, S2 end and next S1 onset

Beats much louder than the rest of their recording are left out (LOUD_BEAT_RATIO): crying,
talking, stethoscope bumps and clipping, which the annotators skipped but the segmenter still
cuts into beats. The audio between the kept beats stays, so the record is still one stretch.

A recording in which the segmenter found no complete beat gets an empty record (no audio, no
bounds); build_loaders leaves those out of every fold.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from models.han_pcg import FRAME_HZ, STRIDE

# A beat whose RMS is above this multiple of its recording's median beat RMS is noise. Chosen on
# validation F1 only (seed 50, default settings): 0.756 keeping every beat, 0.824 with the rule;
# it drops about 5% of beats.
LOUD_BEAT_RATIO = 3.0


def quiet_beats(audio, beats, fs, ratio=LOUD_BEAT_RATIO):
    """The beats (S, 5 seconds) whose RMS is at most `ratio` times the median beat RMS."""
    if len(beats) == 0:
        return beats
    rms = np.array([np.sqrt(np.mean(audio[int(s * fs):int(e * fs)] ** 2)) for s, e in beats[:, [0, 4]]])
    return beats[rms <= ratio * np.median(rms)]


def records_for_seed(cache, seed):
    """(audio, bounds, label) per recording, from seed `seed`'s segmentation, in cache order."""
    if seed not in cache["beats"]:
        raise SystemExit(f"[pcg] the data cache has no segmentation for seed {seed} "
                         f"(it has {sorted(cache['beats'])}); rebuild it with that seed")
    fs = cache["fs"]
    records = []
    for audio, beats, label in zip(cache["audio"], cache["beats"][seed], cache["labels"]):
        beats = quiet_beats(audio, beats, fs)
        if len(beats) == 0:
            records.append((audio[:0], np.zeros((0, 5), dtype=np.int64), int(label)))
            continue
        start, end = beats[0, 0], beats[-1, -1]
        bounds = np.rint((beats - start) * FRAME_HZ).astype(np.int64)
        records.append((audio[int(round(start * fs)):int(round(end * fs))], bounds, int(label)))
    return records


def batch_records(recs):
    """(audio (B, L) zero-padded, bounds (B, S, 5)) tensors from (audio, bounds) records with one
    beat count: the PCG counterpart of stacking ECG (beats, rr) records, for the online
    oversampler's encoder passes."""
    audio = torch.zeros(len(recs), max(len(a) for a, _ in recs))
    for i, (a, _) in enumerate(recs):
        audio[i, :len(a)] = torch.from_numpy(np.asarray(a, dtype=np.float32))
    bounds = torch.from_numpy(np.stack([b for _, b in recs]).astype(np.int64))
    return audio, bounds


def collate_pcg(batch):
    """Pad the audio to the longest in the batch. The keys are the ECG collate's, because the
    training loop hands batch["beats"] and batch["rr"] to the model as its two inputs; for the
    PCG model those are the audio (B, L) and the bounds (B, S, 5)."""
    audio = torch.zeros(len(batch), max(len(item["audio"]) for item in batch))
    for i, item in enumerate(batch):
        audio[i, :len(item["audio"])] = item["audio"]
    bounds = torch.stack([item["bounds"] for item in batch], dim=0)
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    return {"beats": audio, "rr": bounds, "label": labels}


def augment_batch(batch, rng, noise):
    """Training augmentation on one bucketed batch (every record has the same beat count S):
    each record keeps a random run of K consecutive beats, K drawn once per batch from
    [ceil(S/2), S] so the batch stays one beat count; with `noise`, each record also gets a
    random gain (log-normal, sd 0.2) and white noise at a random 25-45 dB SNR."""
    S = len(batch[0]["bounds"])
    K = int(rng.integers((S + 1) // 2, S + 1))
    out = []
    for item in batch:
        b = item["bounds"]
        j = int(rng.integers(0, S - K + 1))
        f0, f1 = int(b[j, 0]), int(b[j + K - 1, 4])
        audio = item["audio"][f0 * STRIDE:f1 * STRIDE]
        if noise:
            audio = audio * float(np.exp(rng.normal(0, 0.2)))
            rms = float(audio.pow(2).mean().sqrt())
            snr = rng.uniform(25, 45)
            audio = audio + torch.from_numpy(
                rng.normal(0, rms * 10 ** (-snr / 20), len(audio)).astype(np.float32))
        out.append({**item, "audio": audio, "bounds": b[j:j + K] - b[j, 0], "num_beats": K})
    return collate_pcg(out)


class PCGDataset(Dataset):
    collate = staticmethod(collate_pcg)

    def __init__(self, data_list, augment="none", seed=0):
        self.data = data_list
        if augment != "none":
            # An instance attribute, so the training loader's collate_fn=ds.collate picks it up
            rng = np.random.default_rng(seed)
            self.collate = lambda batch: augment_batch(batch, rng, noise=augment == "crop_noise")
        # Batches are bucketed on this, so every record in a batch has the same beat count
        self.num_beats = [len(x[1]) for x in data_list]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        audio, bounds, label = self.data[idx]
        return {"audio": torch.from_numpy(audio), "bounds": torch.from_numpy(bounds),
                "label": int(label), "num_beats": len(bounds)}
