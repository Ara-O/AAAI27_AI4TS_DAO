"""Write the fold index files that every run loads through `train.py --split_dir`.

  python tools/make_splits.py --cache cache/sph.pkl \
      --dataset sph --out splits

CirCor uses its own patient-group split (data.datasets.circor.make_splits: test, then five dev
folds that its segmenter is trained across, with fold 0 as validation). It needs no cache:

  python tools/make_splits.py --dataset circor --data_path ../circor --out splits
"""
import argparse
import os
import pickle
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from utils.splits import compute_split, save_split, split_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", help="the data cache (not needed for circor)")
    p.add_argument("--data_path", help="circor only: the CirCor folder")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", default="splits")
    # 0-4 are the evaluation seeds; 50 is the tuning seed (train.py --tune_seed).
    p.add_argument("--seeds", default="0,1,2,3,4,50")
    args = p.parse_args()

    if args.dataset == "circor":
        from data.datasets import circor
        for seed in map(int, args.seeds.split(",")):
            table = circor.make_splits(args.data_path, seed)
            labels = (table["recording_label"] == "Present").to_numpy(np.int64)
            groups = table["patient_group"].to_numpy()
            train_idx, val_idx, test_idx = circor.split_positions(table)
            save_split(split_path(args.out, args.dataset, seed), labels, groups,
                       train_idx, val_idx, test_idx)
            print(f"circor seed {seed}: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
        return

    with open(args.cache, "rb") as f:
        cache = pickle.load(f)
    labels = np.array([r[2] for r in cache["records"]])
    groups = np.array(cache["patient_ids"])

    for seed in map(int, args.seeds.split(",")):
        train_idx, val_idx, test_idx = compute_split(labels, groups, seed)
        save_split(split_path(args.out, args.dataset, seed), labels, groups,
                   train_idx, val_idx, test_idx)
        print(f"{args.dataset} seed {seed}: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")


if __name__ == "__main__":
    main()
