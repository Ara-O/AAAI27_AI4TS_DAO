"""Validation-only comparison of PCG training recipes (CE, tuned CE architecture), seeds 50 and 0-4.

Only validation macro-F1 is read; test logits are written by train.py but not looked at here.
  python scripts/circor_recipe.py            # run what is missing
  python scripts/circor_recipe.py --report   # table of validation scores
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(REPO)
sys.path.insert(0, REPO)
PY = sys.executable
L = "results/circor"
ROOT = f"{L}/recipe"
CACHE = f"{L}/circor_all.pkl"
SEEDS = (50, 0, 1, 2, 3, 4)
GPUS, SLOTS = (0, 1), 3
# Cross-entropy settings tuned before the recipe was chosen (a CirCor search without it).
BASE_HP = json.load(open(f"{L}/hparams/recipe_base_none_none.json"))
NW = ["--beat_norm", "--warmup_epochs", "1"]

# name: (lr, extra flags)
CONFIGS = {
    "base_lr1e-4": (BASE_HP["lr"], []),
    "nw_lr1e-4": (BASE_HP["lr"], NW),
    "nw_crop_lr1e-4": (BASE_HP["lr"], NW + ["--augment", "crop"]),
    "nw_cropnoise_lr1e-4": (BASE_HP["lr"], NW + ["--augment", "crop_noise"]),
    "base_lr1e-3": (1e-3, []),
    "nw_lr1e-3": (1e-3, NW),
    "base_lr3e-3": (3e-3, []),
    "nw_lr3e-3": (3e-3, NW),
    "nw_crop_lr3e-4": (3e-4, NW + ["--augment", "crop"]),
    "nw_cropnoise_lr3e-4": (3e-4, NW + ["--augment", "crop_noise"]),
    "nw_cropnoise_lr5e-4": (5e-4, NW + ["--augment", "crop_noise"]),
    "spec_nw_cropnoise_lr1e-4": (BASE_HP["lr"], NW + ["--augment", "crop_noise", "--spectral"]),
    "spec_nw_cropnoise_lr3e-4": (3e-4, NW + ["--augment", "crop_noise", "--spectral"]),
}


def out_dir(name, s):
    return f"{ROOT}/{name}/seed{s}"


def done(name, s):
    return bool(glob.glob(f"{out_dir(name, s)}/logits_*.npz"))


def command(name, s):
    lr, extra = CONFIGS[name]
    hp = f"{ROOT}/hparams/{name}.json"
    os.makedirs(os.path.dirname(hp), exist_ok=True)
    json.dump({**BASE_HP, "lr": lr}, open(hp, "w"), indent=2)
    out = out_dir(name, s)
    os.makedirs(out, exist_ok=True)
    return ["train.py", "--model", "han_pcg", "--dataset", "circor", "--data_path", "../circor",
            "--data_cache", CACHE, "--split_dir", "splits", "--resample", "none", "--balance", "none",
            "--hparams", hp, "--seeds", str(s), "--output_dir", out, "--save_logits", out] + extra


def report():
    from sklearn.metrics import f1_score, roc_auc_score
    print(f"{'config':22s} " + " ".join(f"{s:>6d}" for s in SEEDS) + "   mean   sd  collapsed  valAUC  P-F1")
    for name in CONFIGS:
        f, auc, pf = [], [], []
        for s in SEEDS:
            g = glob.glob(f"{out_dir(name, s)}/logits_*.npz")
            if not g:
                f.append(np.nan); continue
            z = np.load(g[0])
            pred = z["val_logits"].argmax(1)
            f.append(f1_score(z["val_y"], pred, average="macro"))
            pf.append(f1_score(z["val_y"], pred))
            auc.append(roc_auc_score(z["val_y"], z["val_logits"][:, 1] - z["val_logits"][:, 0]))
        f = np.array(f)
        print(f"{name:22s} " + " ".join(f"{v:6.3f}" for v in f)
              + f"  {np.nanmean(f):.3f} {np.nanstd(f):.3f}  {int(np.sum(f <= 0.5)):>5d}"
              + f"     {np.mean(auc) if auc else np.nan:.3f}  {np.mean(pf) if pf else np.nan:.3f}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--report", action="store_true")
    a.add_argument("--only", default=None, help="comma-separated config names")
    args = a.parse_args()
    if args.report:
        report()
        return
    os.makedirs(f"{ROOT}/logs", exist_ok=True)
    names = args.only.split(",") if args.only else list(CONFIGS)
    queue = [(n, s) for n in names for s in SEEDS if not done(n, s)]
    running = []
    while queue or running:
        for r in list(running):
            if r[0].poll() is not None:
                running.remove(r)
                print(time.strftime("%H:%M:%S"), "done", r[1], r[2], "rc", r[0].returncode, flush=True)
        while queue:
            load = {g: sum(r[3] == g for r in running) for g in GPUS}
            gpu = min(GPUS, key=load.get)
            if load[gpu] >= SLOTS:
                break
            n, s = queue.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
            log = open(f"{ROOT}/logs/{n}_seed{s}.log", "w")
            running.append((subprocess.Popen([PY] + command(n, s), env=env, stdout=log,
                                             stderr=subprocess.STDOUT), n, s, gpu))
        time.sleep(10)
    report()


if __name__ == "__main__":
    main()
