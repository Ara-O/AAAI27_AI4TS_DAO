"""Preprocess a dataset once and write the pickle `train.py --data_cache` reads.

Loading runs the repo's unmodified loaders and extract_all_beats. The worker cap exists because
the default pool crashes on this 192-thread Windows machine; it only sizes the pool, and joblib
keeps task order, so it does not change the data.

  python tools/build_cache.py --dataset sph --data_path ../sph \
      --out cache/sph.pkl

CirCor (PCG) is different: the audio is resampled to 2 kHz and scaled once, and the beats come
from the per-seed segmentations of tools/circor_segmenter.py, so the cache holds every seed's beats
(see data/utils/pcg_dataset.py for how train.py turns them into records):

  python tools/build_cache.py --dataset circor --data_path ../circor \
      --segmentation results/segmentation/circor --out cache/circor.pkl
"""
import argparse
import hashlib
import multiprocessing
import os
import pickle
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)


def records_digest(records, patient_ids):
    h = hashlib.sha1()
    for (beats, rr, label), pid in zip(records, patient_ids):
        h.update(beats.tobytes())
        h.update(rr.tobytes())
        h.update(f"{label}|{pid}\n".encode())
    return h.hexdigest()


def load_circor_audio(data_path, recording, fs_out):
    """One recording at fs_out, divided by its median 1 s RMS (the EDA found peak-based gain
    unusable: the median crest factor is 25)."""
    from math import gcd
    from scipy.signal import resample_poly
    from data.datasets import circor

    x, fs = circor.load_wav(data_path, recording)
    g = gcd(fs, fs_out)
    x = resample_poly(x, fs_out // g, fs // g)
    return (x / circor.robust_scale(x, fs_out)).astype(np.float32)


def build_circor(args):
    import pandas as pd
    from joblib import Parallel, delayed
    from data.datasets import circor
    from models.han_pcg import FS

    table = circor.load_recording_labels(args.data_path)
    seeds = [int(s) for s in args.seeds.split(",")]
    beats = {}
    for seed in seeds:
        seg = os.path.join(args.segmentation, f"seed{seed}")
        # The networks behind these beats were trained on this split; a different one would mean
        # they may have seen this seed's test patients.
        used = pd.read_csv(os.path.join(seg, "models", "splits.csv"))
        split = circor.make_splits(args.data_path, seed)[["recording", "split", "fold"]]
        if not used.equals(split.reset_index(drop=True)):
            raise SystemExit(f"{seg} was segmented on a different split than seed {seed}'s")
        rows = pd.read_csv(os.path.join(seg, "beats.csv"))
        cols = ["start_s", "s1_end_s", "systole_end_s", "s2_end_s", "end_s"]
        by_rec = {r: g.sort_values("beat")[cols].to_numpy(np.float64)
                  for r, g in rows.groupby("recording")}
        beats[seed] = [by_rec.get(r, np.zeros((0, 5))) for r in table["recording"]]
        n_beats = np.array([len(b) for b in beats[seed]])
        print(f"seed {seed}: {n_beats.sum()} beats, median {np.median(n_beats):.0f} per recording, "
              f"{(n_beats == 0).sum()} recordings without a complete beat")

    audio = Parallel(n_jobs=args.load_workers)(
        delayed(load_circor_audio)(args.data_path, r, FS) for r in table["recording"])
    labels = (table["recording_label"] == "Present").to_numpy(np.int64)
    h = hashlib.sha1()
    for a in audio:
        h.update(a.tobytes())
    for s in seeds:
        for b in beats[s]:
            h.update(b.tobytes())
    print(f"circor: {len(audio)} recordings, {labels.sum()} Present, sha1 {h.hexdigest()}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump({"audio": audio, "beats": beats, "fs": FS, "labels": labels,
                     "recordings": list(table["recording"]),
                     "patient_ids": list(table["patient_group"]),
                     "num_classes": len(circor.CLASSES),
                     "class_mapping": {c: i for i, c in enumerate(circor.CLASSES)},
                     "sha1": h.hexdigest()}, f, protocol=4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["sph", "chapman", "circor"])
    p.add_argument("--data_path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--load_workers", type=int, default=32)
    p.add_argument("--segmentation", help="circor only: tools/circor_segmenter.py's --out_dir")
    p.add_argument("--seeds", default="0,1,2,3,4,50",
                   help="circor only: the split seeds whose segmentations to include")
    args = p.parse_args()

    if args.dataset == "circor":
        if not args.segmentation:
            p.error("--dataset circor needs --segmentation")
        build_circor(args)
        return

    multiprocessing.cpu_count = lambda: args.load_workers + 1

    from data.datasets.chapman import load_chapman_dataset
    from data.datasets.sph import load_sph_dataset
    from data.utils.r_peak_processing import extract_all_beats

    loader = {"sph": load_sph_dataset, "chapman": load_chapman_dataset}[args.dataset]
    data_list, patient_ids, num_classes, class_mapping = loader(args.data_path)
    n_loaded = len(data_list)
    records, patient_ids = extract_all_beats(data_list, patient_ids=patient_ids)

    digest = records_digest(records, patient_ids)
    print(f"{args.dataset}: {n_loaded} loaded, {len(records)} kept after beat extraction, "
          f"sha1 {digest}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump({"records": records, "patient_ids": patient_ids, "num_classes": num_classes,
                     "class_mapping": class_mapping, "n_loaded": n_loaded, "sha1": digest},
                    f, protocol=4)


if __name__ == "__main__":
    main()
