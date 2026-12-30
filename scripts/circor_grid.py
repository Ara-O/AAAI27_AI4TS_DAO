"""The CirCor grid (with the PCG recipe below) on a local two-GPU machine: submit.sh's CirCor jobs as a dependency queue.

Tunes (seed 50, q 0.50) -> each arm's seeds 0-4 at every q; the seed-50 L4 encoder bank -> cRT tune;
the L4 q0.50 seeds bank their encoders -> cRT runs; cross-entropy seeds -> post-hoc baselines.
Jobs run SLOTS at a time per GPU. Finished tunes and runs are skipped, so rerunning resumes.

  python scripts/circor_grid.py            # run (or resume) the grid
  python scripts/circor_grid.py --status   # what is done, running, waiting, failed
"""
import argparse
import glob
import os
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(REPO)
PY = sys.executable
L = "results/circor"
ROOT = L
CACHE = f"{L}/circor_all.pkl"
GPUS = (0, 1)
SLOTS = 3
QS = ("0.70", "0.50", "0.35")
SEEDS = (0, 1, 2, 3, 4)
DEPTHS = ("state", "beat", "recording", "penultimate")
LOSSES = ("weighted", "focal", "class_balanced", "logit_adjusted")
ONLINE = "-a1-k5-cap4-pc1"
BANK = f"{ROOT}/circor/offline-penultimate-q0.50_none/stage1"
# The PCG recipe chosen on validation (scripts/circor_recipe.py): beat LayerNorm, one warm-up
# epoch, beat-crop + gain/noise augmentation.
RECIPE = ["--beat_norm", "--warmup_epochs", "1", "--augment", "crop_noise"]
COMMON = ["--model", "han_pcg", "--dataset", "circor", "--data_path", "../circor",
          "--data_cache", CACHE, "--split_dir", "splits"] + RECIPE


def arm_flags(key):
    if key.startswith("none_"):
        return ["--resample", "none", "--balance", key[5:]]
    kind, depth = key.split("-", 1) if key not in ("cbs", "crt") else (key, None)
    return {"offline": ["--resample", "offline_smote", "--depth", str(depth), "--balance", "none"],
            "online": ["--resample", "online_smote", "--depth", str(depth), "--balance", "none"],
            "random": ["--resample", "random_oversample", "--depth", str(depth), "--balance", "none"],
            "cbs": ["--resample", "none", "--sampler", "balanced", "--balance", "none"],
            "crt": ["--resample", "offline_smote", "--depth", "penultimate", "--latent_fill",
                    "cb_sampler", "--balance", "none"]}[kind]


class Job:
    def __init__(self, name, cmd, done, after=(), log=None):
        self.name, self.cmd, self.done_fn, self.after = name, cmd, done, list(after)
        self.log = log or f"{ROOT}/logs/{name}.log"
        self.proc, self.gpu, self.state, self.t0 = None, None, "waiting", None

    def done(self):
        return self.done_fn()


def hparams(key):
    return f"{ROOT}/hparams/{key}.json"


def finished_run(out):
    return any("Averaged Results" in open(f, encoding="utf-8", errors="ignore").read()
               for f in glob.glob(f"{out}/results_*.txt"))


def build_jobs():
    jobs = {}

    def add(job):
        jobs[job.name] = job

    keys = ([f"none_{b}" for b in ("none",) + LOSSES] + [f"offline-{d}" for d in DEPTHS]
            + [f"online-{d}" for d in DEPTHS] + ["random-raw", "random-penultimate", "cbs"])
    for key in keys:
        add(Job(f"tune_{key}", COMMON + arm_flags(key) + [
            "--smote_q", "0.50", "--tune", "--tune_dir", f"{ROOT}/tune", "--hparams_dir", f"{ROOT}/tune",
            "--tune_storage", f"{ROOT}/tune/{key}.db", "--hparams_out", hparams(key)],
            done=lambda k=key: os.path.exists(hparams(k))))

    def runs(key, q, tag, extra=(), after=()):
        names = []
        for s in SEEDS:
            out = f"{ROOT}/circor/{tag}/seed{s}"
            qflag = ["--smote_q", q] if q else []
            add(Job(f"run_{tag}_seed{s}", COMMON + arm_flags(key) + qflag + [
                "--hparams", hparams(key), "--seeds", str(s), "--output_dir", out,
                "--save_logits", out, "--save_synth", out] + list(extra),
                done=lambda o=out: finished_run(o), after=[f"tune_{key}"] + list(after)))
            names.append(f"run_{tag}_seed{s}")
        return names

    ce = runs("none_none", None, "none_none", ["--keep_ckpt"])
    for b in LOSSES:
        runs(f"none_{b}", None, f"none_{b}")
    l4_bank = []
    for d in DEPTHS:
        for q in QS:
            tag = f"offline-{d}-q{q}_none"
            names = runs(f"offline-{d}", q, tag, ["--keep_ckpt", "--save_stage1", f"{ROOT}/circor/{tag}/stage1"])
            if d == "penultimate" and q == "0.50":
                l4_bank = names
    for d in DEPTHS:
        for q in QS:
            extra = ["--keep_ckpt"] + (["--snapshot_epochs", "1,5,10,15,20,25"] if q == "0.50" else [])
            runs(f"online-{d}", q, f"online-{d}-q{q}{ONLINE}_none", extra)
    for d in ("raw", "penultimate"):
        runs(f"random-{d}", "0.50", f"random-{d}-q0.50_none")
    runs("cbs", "0.50", "none-cbs-q0.50_none")

    # cRT: tuned on a seed-50 encoder trained with the tuned L4 settings, retrained on the
    # encoders the L4 q0.50 seeds banked.
    out50 = f"{ROOT}/circor/tuneseed-bank/seed50"
    add(Job("bank_seed50", COMMON + arm_flags("offline-penultimate") + [
        "--smote_q", "0.50", "--hparams", hparams("offline-penultimate"), "--seeds", "50",
        "--output_dir", out50, "--save_stage1", BANK],
        done=lambda: bool(glob.glob(f"{BANK}/stage1_*_seed50.pt")) and finished_run(out50),
        after=["tune_offline-penultimate"]))
    add(Job("tune_crt", COMMON + arm_flags("crt") + [
        "--smote_q", "0.50", "--tune", "--tune_dir", f"{ROOT}/tune", "--hparams_dir", f"{ROOT}/tune",
        "--tune_storage", f"{ROOT}/tune/crt.db", "--hparams_out", hparams("crt"),
        "--stage1_ckpt", BANK, "--hparams", hparams("offline-penultimate")],
        done=lambda: os.path.exists(hparams("crt")), after=["bank_seed50"]))
    runs("crt", None, "crt-penultimate_none", ["--stage1_ckpt", BANK], after=l4_bank)

    ce_dir = f"{ROOT}/circor/none_none"
    add(Job("posthoc_logit_adjust", ["analysis/posthoc_adjustment/logit_adjust.py", "--run_dir", ce_dir],
            done=lambda: os.path.exists(f"{ce_dir}/logit_adjust.csv"), after=ce))
    add(Job("posthoc_tau_norm", ["analysis/posthoc_adjustment/tau_norm.py", "--run_dir", ce_dir,
                                 "--data_cache", CACHE],
            done=lambda: os.path.exists(f"{ce_dir}/tau_norm.csv"), after=ce))
    return jobs


def script(job):
    return job.cmd if job.cmd[0].endswith(".py") else ["train.py"] + job.cmd


def stamp(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(f"{ROOT}/logs/grid.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(jobs):
    done = [j for j in jobs.values() if j.done()]
    print(f"{len(done)}/{len(jobs)} done")
    for prefix in ("tune_", "bank_", "run_", "posthoc_"):
        group = [j for j in jobs.values() if j.name.startswith(prefix)]
        print(f"  {prefix[:-1]:8s} {sum(j.done() for j in group)}/{len(group)}")
    failed = glob.glob(f"{ROOT}/logs/*.failed")
    if failed:
        print("failed:", ", ".join(os.path.basename(f)[:-7] for f in failed))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--status", action="store_true")
    args = p.parse_args()
    os.makedirs(f"{ROOT}/logs", exist_ok=True)
    os.makedirs(f"{ROOT}/hparams", exist_ok=True)
    os.makedirs(f"{ROOT}/tune", exist_ok=True)
    jobs = build_jobs()
    if args.status:
        status(jobs)
        return

    for j in jobs.values():
        if j.done():
            j.state = "done"
    stamp(f"start: {sum(j.state == 'done' for j in jobs.values())}/{len(jobs)} already done")
    running = []
    while True:
        for j in list(running):
            rc = j.proc.poll()
            if rc is None:
                continue
            running.remove(j)
            mins = (time.time() - j.t0) / 60
            if rc == 0 and j.done():
                j.state = "done"
                stamp(f"done   {j.name} ({mins:.1f} min, gpu {j.gpu})")
            else:
                j.state = "failed"
                open(f"{ROOT}/logs/{j.name}.failed", "w").close()
                stamp(f"FAILED {j.name} (exit {rc}, {mins:.1f} min); see {j.log}")
        for j in jobs.values():
            if j.state == "waiting" and any(jobs[a].state == "failed" for a in j.after):
                j.state = "failed"
                stamp(f"skip   {j.name}: a job it needs failed")
        load = {g: sum(r.gpu == g for r in running) for g in GPUS}
        # Tunes and the seed-50 bank gate everything else, so they go first.
        for j in sorted(jobs.values(), key=lambda j: not j.name.startswith(("tune_", "bank_"))):
            if j.state != "waiting" or not all(jobs[a].state == "done" for a in j.after):
                continue
            gpu = min(GPUS, key=lambda g: load[g])
            if load[gpu] >= SLOTS:
                break
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
            if os.path.exists(f"{ROOT}/logs/{j.name}.failed"):
                os.remove(f"{ROOT}/logs/{j.name}.failed")
            j.proc = subprocess.Popen([PY] + script(j), env=env, stdout=open(j.log, "w"),
                                      stderr=subprocess.STDOUT)
            j.gpu, j.state, j.t0 = gpu, "running", time.time()
            load[gpu] += 1
            running.append(j)
            stamp(f"start  {j.name} (gpu {gpu})")
        if not running:
            break
        time.sleep(15)
    left = [j.name for j in jobs.values() if j.state != "done"]
    stamp(f"finished; {len(jobs) - len(left)}/{len(jobs)} done" + (f"; not done: {left}" if left else ""))


if __name__ == "__main__":
    main()
