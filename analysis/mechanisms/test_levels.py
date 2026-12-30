"""Tests of the level interface against the finished runs. Writes out/test_levels_*.csv.

  T1  logits     For every saved model (CE, two-stage L2-L4, on-the-fly L2-L4), the validation
                 and test logits recomputed end to end, and through encode -> forward_from at
                 each depth, against the logits the run saved.
  T2  two-stage  For every two-stage L2-L4 run: the final model's layers below the depth are
                 the banked stage-one model's (frozen means unchanged), and rerunning the
                 synthesis on stage-one training representations gives the logged parents and
                 lambdas.
  T3  on-the-fly The logged pairs of the epoch that follows a snapshot are neighbours (k = 5)
                 in the search space rebuilt from that snapshot. (The exact synthetic vectors
                 of on-the-fly training cannot be rebuilt: the encoder moves every step and
                 only six snapshots per run exist.)

  python analysis/mechanisms/test_levels.py [--tests T1,T2,T3] [--datasets sph,chapman]
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

import mech_utils as U
import levels as L

MODEL_ARMS = (["none_none"]
              + [U.arm_tag("offline", d, q) for d in U.LATENT_DEPTHS for q in U.QS]
              + [U.arm_tag("online", d, q) for d in U.LATENT_DEPTHS for q in U.QS])
ENCODER_PREFIXES = L.ENCODER_PREFIXES


def depth_of(tag):
    return next((d for d in U.LATENT_DEPTHS if f"-{d}-" in tag), None)


def t1(datasets, device):
    rows = []
    for ds in datasets:
        for tag in MODEL_ARMS:
            for seed in U.SEEDS:
                run = U.find_run(ds, tag, seed)
                saved = U.load_logits(run)
                # a two-stage run computed its logits with the layers below its depth frozen
                frozen = depth_of(tag) if tag.startswith("offline") else None
                model = L.load_model(run["model"], device, freeze_below=frozen)
                for part in ("val", "test"):
                    data = L.dataset(ds, saved[f"{part}_idx"])
                    reps = L.encode(model, data, device, logits=True)
                    ref = saved[f"{part}_logits"]
                    row = dict(dataset=ds, arm=tag, seed=seed, part=part,
                               end_to_end=np.abs(reps["logits"] - ref).max())
                    for d in U.LATENT_DEPTHS:
                        z = L.forward_from(model, reps[d], d, device, rr=reps["rr"])
                        row[f"from_{d}"] = np.abs(z - ref).max()
                        row[f"argmax_{d}"] = (z.argmax(1) == ref.argmax(1)).mean()
                    rows.append(row)
                del model
                torch.cuda.empty_cache()
            print(f"T1 {ds} {tag} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(U.OUT, "test_levels_T1.csv"), index=False)
    cols = ["end_to_end"] + [f"from_{d}" for d in U.LATENT_DEPTHS]
    print("\nT1 largest |logit difference| against the saved logits, per dataset:")
    print(df.groupby("dataset")[cols].max().to_string())
    print("T1 lowest argmax agreement:",
          df[[f"argmax_{d}" for d in U.LATENT_DEPTHS]].min().min())


def t2(datasets, device):
    rows = []
    for ds in datasets:
        for d in U.LATENT_DEPTHS:
            for q in U.QS:
                tag = U.arm_tag("offline", d, q)
                for seed in U.SEEDS:
                    run = U.find_run(ds, tag, seed)
                    s1 = torch.load(run["stage1"], map_location="cpu")
                    fin = torch.load(run["model"], map_location="cpu")
                    frozen = [k for k in s1 if k.startswith(ENCODER_PREFIXES[d])]
                    enc_diff = max(float((s1[k] - fin[k]).abs().max()) for k in frozen)
                    head = [k for k in s1 if not k.startswith(ENCODER_PREFIXES[d])]
                    head_diff = max(float((s1[k] - fin[k]).abs().max()) for k in head)

                    with np.load(run["synth"]) as z:
                        log = {k: z[k] for k in z.files}
                    train_idx = U.load_split(ds, seed)[0]
                    assert np.array_equal(log["train_idx"], train_idx)
                    model = L.load_model(run["stage1"], device)
                    reps = L.encode(model, L.dataset(ds, train_idx), device, depths=(d,))
                    re = L.resynthesize_offline(reps, d, seed, float(q))
                    same_n = len(re["cls"]) == len(log["cls"])
                    row = dict(dataset=ds, arm=tag, seed=seed, n_synth=len(log["cls"]),
                               encoder_max_diff=enc_diff, head_max_diff=head_diff, same_n=same_n)
                    if same_n:
                        row.update(
                            cls_match=(re["cls"] == log["cls"]).mean(),
                            source_match=(re["parent_a"] == log["parent_a"]).mean(),
                            neighbour_match=(re["parent_b"] == log["parent_b"]).mean(),
                            lam_max_diff=np.abs(re["lam"] - log["lam"]).max())
                        # logged neighbours that are among the k nearest in the rebuilt space
                        members, feats, _, _ = L.search_space(reps, d, seed)
                        nbrs = L.neighbour_sets(members, feats)
                        row["logged_pair_is_knn"] = np.mean(
                            [b in nbrs[a] for a, b in zip(log["parent_a"], log["parent_b"])])
                        row["self_pairs"] = int((log["parent_a"] == log["parent_b"]).sum())
                    rows.append(row)
                    del model, reps
                    torch.cuda.empty_cache()
                print(f"T2 {ds} {tag} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(U.OUT, "test_levels_T2.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\nT2 per dataset and arm (mean over seeds; min for the match rates):")
    agg = {"n_synth": "mean", "encoder_max_diff": "max", "head_max_diff": "min", "same_n": "min",
           "cls_match": "min", "source_match": "min", "neighbour_match": "min",
           "lam_max_diff": "max", "logged_pair_is_knn": "min", "self_pairs": "max"}
    print(df.groupby(["dataset", "arm"]).agg(agg).to_string())


def t3(datasets, device, sph_seeds=(0, 1), epochs=(1, 20)):
    rows = []
    for ds in datasets:
        seeds = sph_seeds if ds == "sph" else U.SEEDS
        for d in U.LATENT_DEPTHS:
            tag = U.arm_tag("online", d, "0.50")
            for seed in seeds:
                run = U.find_run(ds, tag, seed)
                with np.load(run["synth"]) as z:
                    log = {k: z[k] for k in z.files}
                train_idx = U.load_split(ds, seed)[0]
                data = L.dataset(ds, train_idx)
                for snap in run["snapshots"]:
                    e = int(snap.split("_epoch")[-1][:-3])
                    if e not in epochs:
                        continue
                    model = L.load_model(snap, device)
                    reps = L.encode(model, data, device, depths=(d,))
                    members, feats, _, _ = L.search_space(reps, d, seed)
                    nbrs = L.neighbour_sets(members, feats)
                    # the snapshot after epoch e is the encoder the index of epoch e + 1 is
                    # built from; the log counts epochs from 0, so that is log epoch e
                    m = log["epoch"] == e
                    hit = np.mean([b in nbrs[a] for a, b in
                                   zip(log["parent_a"][m], log["parent_b"][m])])
                    # reference: the same pairs against the index of a different epoch's log
                    rows.append(dict(dataset=ds, arm=tag, seed=seed, snapshot_epoch=e,
                                     n_pairs=int(m.sum()), logged_pair_is_knn=hit,
                                     per_epoch_synth=int(m.sum())))
                    del model, reps
                    torch.cuda.empty_cache()
                print(f"T3 {ds} {tag} seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(U.OUT, "test_levels_T3.csv"), index=False)
    print("\nT3 share of logged on-the-fly pairs that are k = 5 neighbours in the space rebuilt "
          "from the preceding snapshot:")
    print(df.groupby(["dataset", "arm", "snapshot_epoch"]).logged_pair_is_knn
          .agg(["min", "mean"]).to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tests", default="T1,T2,T3")
    p.add_argument("--datasets", default="sph,chapman")
    args = p.parse_args()
    os.makedirs(U.OUT, exist_ok=True)
    device = L.gpu()
    datasets = args.datasets.split(",")
    for name, fn in (("T1", t1), ("T2", t2), ("T3", t3)):
        if name in args.tests.split(","):
            t0 = time.time()
            fn(datasets, device)
            print(f"{name} took {(time.time() - t0) / 60:.1f} min\n", flush=True)


if __name__ == "__main__":
    main()
