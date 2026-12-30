"""submit.sh's SPH and Chapman grid on a local two-GPU machine, as a resumable dependency queue.

The commands, tags and folders are the cluster's (results/grid/...), so results copied
over from the cluster count as done. Each job is checked again right before it starts, so
results copied in while this runs are skipped too.

  python scripts/run_local.py           # run, or resume
  python scripts/run_local.py --list    # every job that still needs doing
  python scripts/run_local.py --status  # counts: done, running, failed

Load. Each job's GPU memory is capped: 44 GB for on-the-fly (online SMOTE) jobs and any retry,
22 GB otherwise. A job only starts if its cap fits the GPU's budget: 44 GB on GPU 0, which also
drives the display, so it takes one job; 90 GB on GPU 1. See BUDGET_GB for why. Jobs run at
below-normal CPU priority, 8 threads each. The number of jobs per GPU is re-read every 20 s
from results/grid/local_slots.txt:
  "1,4"  the default
  "0,4"  start nothing new on GPU 0
  "0,0"  pause: running jobs finish, nothing new starts
Lowering a limit never kills a running job.

A job that crashes (its log ends in a traceback and goes quiet) or hangs (its log stops
changing) is killed. That matters on Windows, where a crashed CUDA process can hang and keep its
GPU memory. Failed runs are retried up to 3 times. An interrupted tune resumes its Optuna study.
"""
import argparse
import glob
import os
import shlex
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(REPO)
PY = sys.executable
ROOT = "results/grid"
LOGS = f"{ROOT}/logs/local"
SLOTS_FILE = f"{ROOT}/local_slots.txt"
DEFAULT_SLOTS = "1,4"
GPUS = ("0", "1")
DATA = {"sph": "../sph", "chapman": "../chapman"}
QS = ("0.70", "0.50", "0.35")
SEEDS = (0, 1, 2, 3, 4)
ONLINE = "-a1-k5-cap4-pc1"
LOSSES = ("weighted", "focal", "class_balanced")
KEYS = (["none_none"] + [f"none_{b}" for b in LOSSES]
        + [f"offline-{d}" for d in ("raw", "segment", "sequence", "penultimate")]
        + [f"online-{d}" for d in ("segment", "sequence", "penultimate")]
        + ["random-raw", "random-penultimate", "cbs"])
MAX_ATTEMPTS = 3
CRASH_IDLE_MIN = 15    # log ends in a traceback and has not changed for this long
HANG_IDLE_MIN = 90     # log has not changed at all for this long (tqdm writes every 30 s)
# GPU memory. Every job runs under a hard cap (capped.py), and the caps booked on a GPU never exceed
# its budget, so the driver never spills into system RAM. GPU 0 keeps over half its 96 GB for the
# display. On-the-fly jobs get the cluster's smallest card (L40S, 44 GB); the rest get half that,
# and a retry gets the full 44.
BUDGET_GB = {"0": 44, "1": 90}
ONLINE_GB = 44
OTHER_GB = 22


def cap_gb(job):
    return ONLINE_GB if job.online or job.attempts >= 1 else OTHER_GB
ENV = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf8", TQDM_MININTERVAL="30",
           OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")


def arm_flags(key):   # common.sh arm_flags
    if key.startswith("none_"):
        return ["--resample", "none", "--balance", key[5:]]
    if key == "cbs":
        return ["--resample", "none", "--sampler", "balanced", "--balance", "none"]
    if key == "crt":
        return ["--resample", "offline_smote", "--depth", "penultimate", "--latent_fill",
                "cb_sampler", "--balance", "none"]
    kind, depth = key.split("-", 1)
    resample = {"offline": "offline_smote", "online": "online_smote", "random": "random_oversample"}[kind]
    return ["--resample", resample, "--depth", depth, "--balance", "none"]


def common_flags(ds):  # common.sh common_flags
    return ["--model", "han_fixed", "--dataset", ds, "--data_path", DATA[ds],
            "--data_cache", f"{ROOT}/cache/{ds}.pkl", "--split_dir", "splits"]


def finished_run(out):  # run.sh's check
    for f in glob.glob(f"{out}/results_*.txt"):
        with open(f, encoding="utf-8", errors="ignore") as fh:
            if "Averaged Results" in fh.read():
                return True
    return False


class Job:
    def __init__(self, name, kind, argv, done, after=(), online=False, rank=0, marker=None):
        self.name, self.kind, self.argv, self.done_fn = name, kind, argv, done
        self.after, self.online, self.rank = list(after), online, rank
        self.marker = marker          # a string unique to this job's command line
        self.state, self.attempts, self.proc, self.gpu, self.t0, self.log = "waiting", 0, None, None, None, None
        self.cap, self.out = 0, None

    def done(self):
        return self.done_fn()


def build_jobs(datasets):
    jobs = {}

    def add(job):
        jobs[job.name] = job
        return job.name

    for ds in datasets:
        hp = lambda key: f"{ROOT}/hparams/{ds}/{key}.json"
        bank = f"{ROOT}/{ds}/offline-penultimate-q0.50_none/stage1"
        cache = add(Job(f"jp_{ds}_cache", "cache", [
            "tools/build_cache.py", "--dataset", ds, "--data_path", DATA[ds],
            "--out", f"{ROOT}/cache/{ds}.pkl", "--load_workers", "8"],
            done=lambda ds=ds: os.path.exists(f"{ROOT}/cache/{ds}.pkl"), rank=0))

        def tune(key, extra=(), after=(), rank=2):
            out = hp(key)
            return add(Job(f"jp_{ds}_tune_{key}", "tune", ["train.py"] + common_flags(ds) + arm_flags(key) + [
                "--smote_q", "0.50", "--tune", "--tune_dir", f"{ROOT}/tune/{ds}",
                "--hparams_dir", f"{ROOT}/tune/{ds}", "--tune_storage", f"{ROOT}/tune/{ds}/{key}.db",
                "--hparams_out", out] + list(extra),
                done=lambda o=out: os.path.exists(o), after=[cache] + list(after),
                online=key.startswith("online-"), rank=rank, marker=out))

        def seeds(key, q, tag, extra=(), after=(), rank=10):
            names = []
            for s in SEEDS:
                out = f"{ROOT}/{ds}/{tag}/seed{s}"
                qflag = ["--smote_q", q] if q else []
                names.append(add(Job(f"jp_{ds}_run_{tag}_seed{s}", "run", ["train.py"] + common_flags(ds)
                    + arm_flags(key) + qflag + ["--hparams", hp(key), "--seeds", str(s),
                    "--output_dir", out, "--save_logits", out, "--save_synth", out] + list(extra),
                    done=lambda o=out: finished_run(o), after=[f"jp_{ds}_tune_{key}"] + list(after),
                    online=key.startswith("online-"), rank=rank, marker=out)))
            return names

        for key in KEYS:
            tune(key, rank=2 if key.startswith("online-") else 3)

        # Cross-entropy and the three losses; the CE models are kept for the post-hoc baselines.
        ce = seeds("none_none", None, "none_none", ["--keep_ckpt"], rank=10)
        ce_dir = f"{ROOT}/{ds}/none_none"
        add(Job(f"jp_{ds}_posthoc_logit_adjust", "posthoc",
                ["analysis/posthoc_adjustment/logit_adjust.py", "--run_dir", ce_dir],
                done=lambda d=ce_dir: os.path.exists(f"{d}/logit_adjust.csv"), after=ce, rank=4))
        add(Job(f"jp_{ds}_posthoc_tau_norm", "posthoc",
                ["analysis/posthoc_adjustment/tau_norm.py", "--run_dir", ce_dir,
                 "--data_cache", f"{ROOT}/cache/{ds}.pkl"],
                done=lambda d=ce_dir: os.path.exists(f"{d}/tau_norm.csv"), after=ce, rank=4))
        for b in LOSSES:
            seeds(f"none_{b}", None, f"none_{b}", rank=10)

        # Interpolation at every depth and q; L2-L4 keep their models and bank their stage one.
        l4_bank = []
        for d in ("raw", "segment", "sequence", "penultimate"):
            for q in QS:
                tag = f"offline-{d}-q{q}_none"
                extra = [] if d == "raw" else ["--keep_ckpt", "--save_stage1", f"{ROOT}/{ds}/{tag}/stage1"]
                names = seeds(f"offline-{d}", q, tag, extra, rank=12)
                if d == "penultimate" and q == "0.50":
                    l4_bank = names
        for d in ("segment", "sequence", "penultimate"):
            for q in QS:
                extra = ["--keep_ckpt"] + (["--snapshot_epochs", "1,5,10,15,20,25"] if q == "0.50" else [])
                seeds(f"online-{d}", q, f"online-{d}-q{q}{ONLINE}_none", extra, rank=14)

        # Resampling without synthesis, q=0.50 only.
        for d in ("raw", "penultimate"):
            seeds(f"random-{d}", "0.50", f"random-{d}-q0.50_none", rank=11)
        seeds("cbs", "0.50", "none-cbs-q0.50_none", rank=11)

        # cRT: tuned on a seed-50 encoder trained with the tuned L4 settings, then retrained on the
        # five encoders the L4 q=0.50 seeds bank.
        out50 = f"{ROOT}/{ds}/tuneseed-bank/seed50"
        bank50 = add(Job(f"jp_{ds}_run_tuneseed-bank", "bank", ["train.py"] + common_flags(ds)
            + arm_flags("offline-penultimate") + ["--smote_q", "0.50",
            "--hparams", hp("offline-penultimate"), "--seeds", "50", "--output_dir", out50,
            "--save_logits", out50, "--save_synth", out50, "--save_stage1", bank],
            done=lambda o=out50: finished_run(o), after=[f"jp_{ds}_tune_offline-penultimate"],
            rank=1, marker=out50))
        tune("crt", ["--stage1_ckpt", bank, "--hparams", hp("offline-penultimate")], after=[bank50], rank=1)
        seeds("crt", None, "crt-penultimate_none", ["--stage1_ckpt", bank], after=l4_bank, rank=13)
    return jobs


def read_slots():
    try:
        with open(SLOTS_FILE, encoding="utf-8") as f:
            vals = [int(v) for v in f.read().strip().split(",")]
        if len(vals) == len(GPUS):
            return dict(zip(GPUS, vals))
    except (OSError, ValueError):
        pass
    return dict(zip(GPUS, map(int, DEFAULT_SLOTS.split(","))))


def gpu_free_gb():
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    out = {}
    for line in r.stdout.splitlines():
        try:
            i, free = line.split(",")
            out[i.strip()] = float(free) / 1024
        except ValueError:
            pass
    return out


def live_command_lines():
    """Command lines of the python processes running now (so a restarted runner doesn't double-start)."""
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                        "ForEach-Object { $_.CommandLine }"], capture_output=True, text=True)
    return [l.replace("\\", "/") for l in r.stdout.splitlines() if "train.py" in l or "posthoc" in l]


def log_state(path):
    """(minutes since the log last changed, whether its tail holds a traceback)."""
    try:
        idle = (time.time() - os.path.getmtime(path)) / 60
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 3000))
            return idle, b"Traceback (most recent call last)" in f.read()
    except OSError:
        return 0.0, False


def stamp(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(f"{LOGS}/runner.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def log_gpu(path):
    """The GPU the last attempt in a job log was started on."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            hits = [l.split()[4] for l in f if l.startswith("=== attempt ")]
        return hits[-1] if hits else GPUS[-1]
    except OSError:
        return GPUS[-1]


def describe(jobs, show_names):
    todo = [j for j in jobs.values() if not j.done()]
    print(f"{len(jobs) - len(todo)}/{len(jobs)} jobs done, {len(todo)} to do")
    for ds in DATA:
        mine = [j for j in todo if j.name.startswith(f"jp_{ds}_")]
        if not mine:
            continue
        print(f"\n{ds}: {len(mine)} to do")
        for kind in ("cache", "bank", "tune", "posthoc"):
            group = [j.name[len(f"jp_{ds}_"):] for j in mine if j.kind == kind]
            if group:
                print(f"  {kind:8s} {len(group):3d}  {', '.join(group)}")
        arms = {}
        for j in mine:
            if j.kind == "run":
                tag, seed = j.name[len(f"jp_{ds}_run_"):].rsplit("_seed", 1)
                arms.setdefault(tag, []).append(seed)
        print(f"  run      {sum(map(len, arms.values())):3d}  seed runs over {len(arms)} arms")
        if show_names:
            for tag, s in arms.items():
                print(f"    {tag:45s} seeds {','.join(s)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="sph,chapman")
    p.add_argument("--list", action="store_true", help="list every job that still needs doing")
    p.add_argument("--status", action="store_true", help="counts only")
    args = p.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    jobs = build_jobs(args.datasets.split(","))
    if args.list or args.status:
        describe(jobs, show_names=args.list)
        failed = glob.glob(f"{LOGS}/*.failed")
        if failed:
            print("\nfailed:", ", ".join(os.path.basename(f)[:-7] for f in failed))
        return
    if not os.path.exists(SLOTS_FILE):
        with open(SLOTS_FILE, "w", encoding="utf-8") as f:
            f.write(DEFAULT_SLOTS + "\n")

    for j in jobs.values():
        if j.done():
            j.state = "done"
    stamp(f"start: {sum(j.state == 'done' for j in jobs.values())}/{len(jobs)} already done; "
          f"slots {read_slots()}")
    running, external, last_scan = [], {}, 0.0
    while True:
        now = time.time()
        if now - last_scan > 120:   # jobs a previous runner left running count as running here
            lines = live_command_lines()
            ours = {j.name for j in running}
            external = {}
            for j in jobs.values():
                if j.state == "waiting" and j.marker and j.name not in ours and any(j.marker in l for l in lines):
                    external[j.name] = log_gpu(f"{LOGS}/{j.name}.log")
            last_scan = now
        slots = read_slots()

        for j in list(running):
            rc = j.proc.poll()
            if rc is None:
                idle, crashed = log_state(j.log)
                if (crashed and idle > CRASH_IDLE_MIN) or idle > HANG_IDLE_MIN:
                    j.proc.kill()
                    stamp(f"killed {j.name}: {'crashed' if crashed else 'hung'}, log idle {idle:.0f} min")
                continue
            running.remove(j)
            j.out.close()
            mins = (time.time() - j.t0) / 60
            if rc == 0 and j.done():
                j.state = "done"
                stamp(f"done   {j.name} ({mins:.0f} min, gpu {j.gpu})")
            elif j.attempts < MAX_ATTEMPTS:
                j.state = "waiting"
                stamp(f"retry  {j.name} (exit {rc} after {mins:.0f} min, attempt {j.attempts})")
            else:
                j.state = "failed"
                open(f"{LOGS}/{j.name}.failed", "w").close()
                stamp(f"FAILED {j.name} (exit {rc}); see {j.log}")
        for j in jobs.values():
            if j.state == "waiting" and any(jobs[a].state in ("failed", "blocked") for a in j.after):
                j.state = "blocked"
                stamp(f"blocked {j.name}: a job it needs failed")

        load = {g: sum(r.gpu == g for r in running) for g in GPUS}
        booked = {g: sum(r.cap for r in running if r.gpu == g) for g in GPUS}
        for name, g in external.items():
            load[g] += 1
            booked[g] += ONLINE_GB
        ready = sorted((j for j in jobs.values() if j.state == "waiting" and j.name not in external
                        and all(jobs[a].state == "done" for a in j.after)),
                       key=lambda j: (j.rank, j.name))
        mem = gpu_free_gb() if ready else {}
        for j in ready:
            if j.done():                       # copied in from the cluster since the last check
                j.state = "done"
                stamp(f"found  {j.name} (already done)")
                continue
            # Its cap must fit the GPU's budget next to the caps already booked there, and the
            # memory must really be free (nothing else, e.g. a hung process, is holding it).
            cap = cap_gb(j)
            free = [g for g in GPUS if load[g] < slots[g] and booked[g] + cap <= BUDGET_GB[g]
                    and mem.get(g, 1e9) >= cap + 2]
            if not free:
                continue
            gpu = max(free, key=lambda g: (BUDGET_GB[g] - booked[g], g))
            j.attempts += 1
            j.cap = cap
            j.log = f"{LOGS}/{j.name}.log"
            with open(j.log, "a", encoding="utf-8") as f:
                f.write(f"\n=== attempt {j.attempts} gpu {gpu} cap {cap} GB {time.ctime()}\n"
                        f"{shlex.join(j.argv)}\n")
            j.out = open(j.log, "a", encoding="utf-8")
            j.proc = subprocess.Popen([PY, "scripts/capped.py"] + j.argv, stdout=j.out,
                                      stderr=subprocess.STDOUT,
                                      env=dict(ENV, CUDA_VISIBLE_DEVICES=gpu, GPU_MEM_GB=str(cap)),
                                      creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            j.gpu, j.state, j.t0 = gpu, "running", time.time()
            load[gpu] += 1
            booked[gpu] += cap
            mem[gpu] -= cap                   # nvidia-smi won't see the new job's memory yet
            running.append(j)
            stamp(f"start  {j.name} (gpu {gpu}, cap {cap} GB)")

        waiting = [j for j in jobs.values() if j.state == "waiting"]
        if not running and not external and not waiting:
            break
        time.sleep(20)
    left = [j.name for j in jobs.values() if j.state != "done"]
    stamp(f"finished: {len(jobs) - len(left)}/{len(jobs)} done" + (f"; not done: {left}" if left else ""))


if __name__ == "__main__":
    main()
