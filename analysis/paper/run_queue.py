"""Queue for the runs R1, R2, R3 and A3 (see analysis/paper/README.md). train.py is used unchanged.

R1  Interpolation against duplication at equal settings. Each grid arm rerun with
    --smote_alpha 0.001 (every synthetic sample is a copy of one real parent), every other flag
    as in its grid run: SPH L1, on-the-fly L2, L4; Chapman L1, on-the-fly L2, L3, L4.
R2  Chapman, plain cross-entropy on a cache whose RR intervals are multiplied by 30, with the CE
    arm's settings and with the L4 arm's (stage-one) settings.
R3  SPH, class-balanced sampling (q = 0.50) with the CE arm's settings on the RR x 30 cache.
A3  CirCor, evaluation only: each two-stage arm's banked stage-one model (q = 0.50) is loaded
    with --stage1_ckpt and --resample none, so no gradient step is taken, and scored on test.

Outputs: analysis/paper/runs/<dataset>/<name>/seed<n>/ (results, logits, job.log; models are
git-ignored). Finished runs are skipped, so the queue can be restarted at any time.

GPU rules (two local GPUs; GPU 0 also drives a display, so it is kept lightly loaded):
  GPU 0: at most `gpu0_jobs` jobs at once (default 2), each capped at 22 GB; never an SPH
         on-the-fly job, never a retry.
  GPU 1: jobs booked against `gpu1_gb` (default 90): SPH on-the-fly and every retry at 44 GB,
         Chapman on-the-fly at 44 GB, the rest at 22 GB.
Edit analysis/paper/slots.txt while the queue runs ("gpu0_jobs 1", "gpu0_jobs 0" to pause GPU 0,
"gpu1_gb 44", ...); running jobs are never killed, the change applies to the next start.
Every job runs through scripts/capped.py at below-normal CPU priority.

  python analysis/paper/run_queue.py --make_cache   # Chapman RR x 30, once
  python analysis/paper/run_queue.py --list
  python analysis/paper/run_queue.py                # run everything
"""
import argparse
import glob
import os
import pickle
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RUNS = os.path.join(HERE, "runs")
CACHE = os.path.join(HERE, "cache")
SLOTS = os.path.join(HERE, "slots.txt")
LOG = os.path.join(RUNS, "runner.log")
PY = sys.executable
JP = "results/grid"
DATA = {"sph": "../sph", "chapman": "../chapman"}
SEEDS = (0, 1, 2, 3, 4)
SMALL_GB, BIG_GB = 22, 44
ENV = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf8", TQDM_MININTERVAL="30",
           OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")

SPH_RR30 = "analysis/mechanisms/cache/sph_rr_x30.pkl"       # built by analysis/mechanisms/run_training.py (X2)
CHAPMAN_RR30 = "analysis/paper/cache/chapman_rr_x30.pkl"
R1_ARMS = {"sph": [("offline", "raw"), ("online", "segment"), ("online", "penultimate")],
           "chapman": [("offline", "raw"), ("online", "segment"), ("online", "sequence"),
                       ("online", "penultimate")]}
PCG_RECIPE = ["--beat_norm", "--warmup_epochs", "1", "--augment", "crop_noise"]
PCG_DEPTHS = ("state", "beat", "recording", "penultimate")
PCG_ROOT = "results/circor"


def make_cache(scale=30):
    with open(os.path.join(REPO, JP, "cache", "chapman.pkl"), "rb") as f:
        cache = pickle.load(f)
    out = dict(cache)
    out["records"] = [(b, (rr * scale).astype(rr.dtype), y) for b, rr, y in cache["records"]]
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(REPO, CHAPMAN_RR30), "wb") as f:
        pickle.dump(out, f, protocol=4)
    print("wrote", CHAPMAN_RR30, "records", len(out["records"]))


def ecg_common(ds, cache=None):
    return ["train.py", "--model", "han_fixed", "--dataset", ds, "--data_path", DATA[ds],
            "--data_cache", cache or f"{JP}/cache/{ds}.pkl", "--split_dir", "splits"]


class Job:
    def __init__(self, item, ds, name, seed, argv, sph_online=False, online=False, rank=0):
        self.item, self.ds, self.name, self.seed, self.argv = item, ds, name, seed, argv
        self.sph_online, self.online, self.rank = sph_online, online, rank
        self.dir = os.path.join(RUNS, ds, name, f"seed{seed}")
        self.attempts, self.proc, self.gpu, self.cap, self.t0, self.out = 0, None, None, 0, 0, None

    @property
    def label(self):
        return f"{self.item} {self.ds} {self.name} seed {self.seed}"

    def need_gb(self):
        return BIG_GB if (self.online or self.attempts >= 1) else SMALL_GB

    def finished(self):
        for f in glob.glob(os.path.join(self.dir, "results_*.txt")):
            with open(f, encoding="utf-8", errors="ignore") as fh:
                if "Averaged Results" in fh.read():
                    return True
        return False


def jobs():
    out = []
    for seed in SEEDS:
        for ds, arms in R1_ARMS.items():
            for kind, depth in arms:
                key = f"{kind}-{depth}"
                d = os.path.join(RUNS, ds, f"dup@{key}", f"seed{seed}")
                resample = "offline_smote" if kind == "offline" else "online_smote"
                argv = ecg_common(ds) + [
                    "--resample", resample, "--depth", depth, "--balance", "none",
                    "--smote_q", "0.50", "--smote_alpha", "0.001",
                    "--hparams", f"{JP}/hparams/{ds}/{key}.json", "--seeds", str(seed),
                    "--output_dir", d, "--save_logits", d, "--save_synth", d]
                if kind == "online":
                    argv.append("--keep_ckpt")
                online = kind == "online"
                rank = 0 if (online and ds == "sph") else (1 if ds == "sph" else 3)
                out.append(Job("R1", ds, f"dup@{key}", seed, argv,
                               sph_online=online and ds == "sph", online=online, rank=rank))
        d = os.path.join(RUNS, "sph", "cbs@ce-arm-rr-x30", f"seed{seed}")
        out.append(Job("R3", "sph", "cbs@ce-arm-rr-x30", seed, ecg_common("sph", SPH_RR30) + [
            "--resample", "none", "--sampler", "balanced", "--balance", "none", "--smote_q", "0.50",
            "--hparams", f"{JP}/hparams/sph/none_none.json", "--seeds", str(seed),
            "--output_dir", d, "--save_logits", d, "--keep_ckpt"], rank=1))
        for label, key in (("ce-arm", "none_none"), ("L4-arm", "offline-penultimate")):
            name = f"ce@{label}-rr-x30"
            d = os.path.join(RUNS, "chapman", name, f"seed{seed}")
            out.append(Job("R2", "chapman", name, seed, ecg_common("chapman", CHAPMAN_RR30) + [
                "--resample", "none", "--balance", "none",
                "--hparams", f"{JP}/hparams/chapman/{key}.json", "--seeds", str(seed),
                "--output_dir", d, "--save_logits", d, "--keep_ckpt"], rank=2))
        for depth in PCG_DEPTHS:
            name = f"stage1@offline-{depth}"
            d = os.path.join(RUNS, "circor", name, f"seed{seed}")
            out.append(Job("A3", "circor", name, seed, [
                "train.py", "--model", "han_pcg", "--dataset", "circor", "--data_path", "../circor",
                "--data_cache", "results/circor/circor_all.pkl", "--split_dir", "splits"] + PCG_RECIPE + [
                "--resample", "none", "--balance", "none",
                "--stage1_ckpt", f"{PCG_ROOT}/circor/offline-{depth}-q0.50_none/stage1",
                "--hparams", f"{PCG_ROOT}/hparams/offline-{depth}.json", "--seeds", str(seed),
                "--output_dir", d, "--save_logits", d], rank=2))
    return sorted(out, key=lambda j: (j.rank, j.seed))


def read_slots():
    s = {"gpu0_jobs": 2, "gpu1_gb": 90}
    try:
        with open(SLOTS) as f:
            for line in f:
                parts = line.split("#")[0].split()
                if len(parts) == 2 and parts[0] in s:
                    s[parts[0]] = int(parts[1])
    except OSError:
        pass
    s["gpu0_jobs"] = max(0, min(s["gpu0_jobs"], 2))       # never more than two on the display GPU
    s["gpu1_gb"] = max(0, min(s["gpu1_gb"], 90))
    return s


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def start(j, gpu, cap):
    os.makedirs(j.dir, exist_ok=True)
    j.attempts += 1
    j.gpu, j.cap, j.t0 = gpu, cap, time.time()
    j.out = open(os.path.join(j.dir, "job.log"), "a", encoding="utf-8")
    j.out.write(f"\n=== attempt {j.attempts} {time.ctime()} gpu {gpu} cap {cap} GB\n{' '.join(j.argv)}\n")
    j.out.flush()
    j.proc = subprocess.Popen([PY, "scripts/capped.py"] + j.argv, cwd=REPO,
                              stdout=j.out, stderr=subprocess.STDOUT,
                              env=dict(ENV, CUDA_VISIBLE_DEVICES=gpu, GPU_MEM_GB=str(cap)),
                              creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    log(f"start  {j.label} (gpu {gpu}, cap {cap} GB, attempt {j.attempts})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("--make_cache", action="store_true")
    args = p.parse_args()
    if args.make_cache:
        make_cache()
        return
    all_jobs = jobs()
    todo = [j for j in all_jobs if not j.finished()]
    if args.list:
        print(f"{len(all_jobs) - len(todo)} of {len(all_jobs)} finished, {len(todo)} to do")
        for j in todo:
            print(" ", j.label, "| sph-online" if j.sph_online else "")
        return
    if not os.path.exists(os.path.join(REPO, CHAPMAN_RR30)):
        raise SystemExit(f"missing {CHAPMAN_RR30}; run with --make_cache first")
    os.makedirs(RUNS, exist_ok=True)
    log(f"queue: {len(all_jobs) - len(todo)} of {len(all_jobs)} finished, {len(todo)} to do; "
        f"slots {read_slots()}")
    running, failed = [], []
    while todo or running:
        for j in list(running):
            rc = j.proc.poll()
            if rc is None:
                continue
            running.remove(j)
            j.out.close()
            mins = (time.time() - j.t0) / 60
            if rc == 0 and j.finished():
                log(f"done   {j.label} ({mins:.0f} min, gpu {j.gpu})")
            elif j.attempts < 2:
                log(f"retry  {j.label} (exit {rc} after {mins:.0f} min; next attempt on gpu 1 at {BIG_GB} GB)")
                todo.insert(0, j)
            else:
                log(f"FAILED {j.label} (exit {rc}); see {j.dir}/job.log")
                failed.append(j)
        s = read_slots()
        # GPU 1 first: SPH on-the-fly jobs are the longest and may run only there.
        used1 = sum(j.cap for j in running if j.gpu == "1")
        for j in list(todo):
            if used1 + j.need_gb() <= s["gpu1_gb"]:
                todo.remove(j)
                start(j, "1", j.need_gb())
                running.append(j)
                used1 += j.cap
        n0 = sum(1 for j in running if j.gpu == "0")
        for j in list(todo):
            if n0 >= s["gpu0_jobs"]:
                break
            if j.sph_online or j.attempts >= 1:
                continue
            todo.remove(j)
            start(j, "0", SMALL_GB)
            running.append(j)
            n0 += 1
        time.sleep(20)
    log(f"all jobs ended; {len(failed)} failed" + (": " + ", ".join(j.label for j in failed) if failed else ""))


if __name__ == "__main__":
    main()
