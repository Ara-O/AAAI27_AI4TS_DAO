"""Full training runs for T3 and X2, queued on GPU 1. train.py is used unchanged.

T3  Settings against method. Each run pairs one arm's method with another arm's tuned settings:
      ce@<arm>   plain cross-entropy with the settings file of <arm>
      cbs@ce     class-balanced sampling (q = 0.50) with the cross-entropy arm's settings
    Arms whose settings files are identical are run once (SPH: L1 interpolation and on-the-fly
    L4 share a file; Chapman: on-the-fly L2 and L3 share one).
X2  RR rescaling (SPH). Cross-entropy with a weak setting (the CE arm's, the L3 two-stage arm's)
    on a copy of the data cache whose RR intervals are multiplied by 10 or 30. Nothing else
    changes. Scale 1 already exists: the CE arm, and the L3 arm's stage-one models.

Outputs go to analysis/mechanisms/runs/<dataset>/<name>/seed<n>/ (results, logits, model).
Finished runs are skipped, so the script can be restarted.

  python analysis/mechanisms/run_training.py --make_caches   # X2 caches, once
  python analysis/mechanisms/run_training.py [--jobs 3] [--list]

Every job runs through scripts/capped.py with a 22 GB GPU memory cap on GPU 1 (GPU 0
drives the display), at below-normal CPU priority.
"""
import argparse
import glob
import os
import pickle
import subprocess
import sys
import time

import mech_utils as U

RUNS = os.path.join(U.REPO, "analysis", "mechanisms", "runs")
PY = os.path.join(U.REPO, ".venv", "Scripts", "python.exe")
DATA = {"sph": "../sph", "chapman": "../chapman"}
RR_SCALES = (10, 30)
CAP_GB = 22

T3_SETTINGS = {
    "sph": {"ce@L1-interp+otf-L4": "offline-raw", "ce@otf-L2": "online-segment", "ce@cbs": "cbs"},
    "chapman": {"ce@L1-interp": "offline-raw", "ce@otf-L2+L3": "online-segment",
                "ce@otf-L4": "online-penultimate", "ce@cbs": "cbs"},
}
X2_SETTINGS = {"ce-arm": "none_none", "L3-arm": "offline-sequence"}


def hp(ds, key):
    return os.path.join(U.ROOT, "hparams", ds, key + ".json")


def rr_cache(scale):
    return os.path.join(U.REPO, "analysis", "mechanisms", "cache", f"sph_rr_x{scale}.pkl")


def make_caches():
    with open(os.path.join(U.ROOT, "cache", "sph.pkl"), "rb") as f:
        cache = pickle.load(f)
    for scale in RR_SCALES:
        out = dict(cache)
        out["records"] = [(b, (rr * scale).astype(rr.dtype), y) for b, rr, y in cache["records"]]
        os.makedirs(os.path.dirname(rr_cache(scale)), exist_ok=True)
        with open(rr_cache(scale), "wb") as f:
            pickle.dump(out, f, protocol=4)
        print("wrote", rr_cache(scale))


def jobs():
    out = []

    def add(ds, name, seed, flags, cache=None):
        d = os.path.join(RUNS, ds, name, f"seed{seed}")
        argv = ["train.py", "--model", "han_fixed", "--dataset", ds, "--data_path", DATA[ds],
                "--data_cache", cache or os.path.join(U.ROOT, "cache", f"{ds}.pkl"),
                "--split_dir", "splits", "--seeds", str(seed), "--output_dir", d,
                "--save_logits", d, "--keep_ckpt"] + flags
        out.append(dict(ds=ds, name=name, seed=seed, dir=d, argv=argv))

    for seed in U.SEEDS:                      # seed-major, so every arm fills in evenly
        for ds in ("chapman", "sph"):
            for name, key in T3_SETTINGS[ds].items():
                add(ds, name, seed, ["--resample", "none", "--balance", "none", "--hparams", hp(ds, key)])
            add(ds, "cbs@ce", seed, ["--resample", "none", "--sampler", "balanced", "--balance", "none",
                                     "--smote_q", "0.50", "--hparams", hp(ds, "none_none")])
        for scale in RR_SCALES:
            for label, key in X2_SETTINGS.items():
                add("sph", f"ce@{label}-rr-x{scale}", seed,
                    ["--resample", "none", "--balance", "none", "--hparams", hp("sph", key)],
                    cache=rr_cache(scale))
    return out


def finished(d):
    for f in glob.glob(os.path.join(d, "results_*.txt")):
        with open(f, encoding="utf-8", errors="ignore") as fh:
            if "Averaged Results" in fh.read():
                return True
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--list", action="store_true")
    p.add_argument("--make_caches", action="store_true")
    args = p.parse_args()
    if args.make_caches:
        make_caches()
        return
    todo = [j for j in jobs() if not finished(j["dir"])]
    print(f"{len(jobs()) - len(todo)} of {len(jobs())} runs finished, {len(todo)} to do", flush=True)
    if args.list:
        for j in todo:
            print(" ", j["ds"], j["name"], "seed", j["seed"])
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", GPU_MEM_GB=str(CAP_GB),
               PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf8", TQDM_MININTERVAL="30",
               OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")
    running, attempts = [], {}
    while todo or running:
        for j in list(running):
            rc = j["proc"].poll()
            if rc is None:
                continue
            running.remove(j)
            j["out"].close()
            mins = (time.time() - j["t0"]) / 60
            if rc == 0 and finished(j["dir"]):
                print(f"done   {j['ds']} {j['name']} seed {j['seed']} ({mins:.0f} min)", flush=True)
            elif attempts[j["dir"]] < 2:
                print(f"retry  {j['ds']} {j['name']} seed {j['seed']} (exit {rc})", flush=True)
                todo.insert(0, j)
            else:
                print(f"FAILED {j['ds']} {j['name']} seed {j['seed']} (exit {rc}); see {j['dir']}/job.log",
                      flush=True)
        while todo and len(running) < args.jobs:
            j = todo.pop(0)
            os.makedirs(j["dir"], exist_ok=True)
            attempts[j["dir"]] = attempts.get(j["dir"], 0) + 1
            j["out"] = open(os.path.join(j["dir"], "job.log"), "a", encoding="utf-8")
            j["out"].write(f"\n=== attempt {attempts[j['dir']]} {time.ctime()}\n{' '.join(j['argv'])}\n")
            j["out"].flush()
            j["proc"] = subprocess.Popen([PY, "scripts/capped.py"] + j["argv"], cwd=U.REPO,
                                         stdout=j["out"], stderr=subprocess.STDOUT, env=env,
                                         creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
            j["t0"] = time.time()
            running.append(j)
        time.sleep(15)
    print("all runs finished", flush=True)


if __name__ == "__main__":
    main()
