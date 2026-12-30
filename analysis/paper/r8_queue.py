"""R8: SPH on-the-fly L3 with duplication, the eighth R1 comparison.

Same flags as the grid run `online-sequence-q0.50-a1-k5-cap4-pc1_none` plus --smote_alpha 0.001,
exactly as run_queue.py builds the other R1 duplication jobs (no --snapshot_epochs, as there).
Outputs go to analysis/paper/runs/sph/dup@online-sequence/seed<n>/; finished seeds are skipped.

GPU rule for this queue:
  GPU 1: up to two jobs at 44 GB each.
  GPU 0: at most `r8_gpu0_jobs` (0 or 1, from slots.txt) job at 44 GB, so over half the
         display GPU stays free. Set "r8_gpu0_jobs 0" in slots.txt to keep GPU 0 out; running
         jobs are never killed. A retry always goes to GPU 1.

  python analysis/paper/r8_queue.py --list
  python analysis/paper/r8_queue.py
"""
import argparse
import os
import time

import run_queue as Q

NAME, KEY = "dup@online-sequence", "online-sequence"
GB = Q.BIG_GB


def jobs():
    out = []
    for seed in Q.SEEDS:
        d = os.path.join(Q.RUNS, "sph", NAME, f"seed{seed}")
        argv = Q.ecg_common("sph") + [
            "--resample", "online_smote", "--depth", "sequence", "--balance", "none",
            "--smote_q", "0.50", "--smote_alpha", "0.001",
            "--hparams", f"{Q.JP}/hparams/sph/{KEY}.json", "--seeds", str(seed),
            "--output_dir", d, "--save_logits", d, "--save_synth", d, "--keep_ckpt"]
        out.append(Q.Job("R8", "sph", NAME, seed, argv, sph_online=True, online=True))
    return out


def gpu0_allowed():
    n = 1
    try:
        with open(Q.SLOTS) as f:
            for line in f:
                parts = line.split("#")[0].split()
                if len(parts) == 2 and parts[0] == "r8_gpu0_jobs":
                    n = int(parts[1])
    except OSError:
        pass
    return max(0, min(n, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    all_jobs = jobs()
    todo = [j for j in all_jobs if not j.finished()]
    if args.list:
        print(f"{len(all_jobs) - len(todo)} of {len(all_jobs)} finished, {len(todo)} to do")
        for j in todo:
            print(" ", j.label, "|", " ".join(j.argv))
        return
    os.makedirs(Q.RUNS, exist_ok=True)
    Q.log(f"R8 queue: {len(all_jobs) - len(todo)} of {len(all_jobs)} finished, {len(todo)} to do; "
          f"r8_gpu0_jobs {gpu0_allowed()}")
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
                Q.log(f"done   {j.label} ({mins:.0f} min, gpu {j.gpu})")
            elif j.attempts < 2:
                Q.log(f"retry  {j.label} (exit {rc} after {mins:.0f} min; next attempt on gpu 1)")
                todo.insert(0, j)
            else:
                Q.log(f"FAILED {j.label} (exit {rc}); see {j.dir}/job.log")
                failed.append(j)
        for j in list(todo):
            if sum(1 for r in running if r.gpu == "1") >= 2:
                break
            todo.remove(j)
            Q.start(j, "1", GB)
            running.append(j)
        for j in list(todo):
            if sum(1 for r in running if r.gpu == "0") >= gpu0_allowed() or j.attempts >= 1:
                break
            todo.remove(j)
            Q.start(j, "0", GB)
            running.append(j)
        time.sleep(20)
    Q.log(f"R8 queue ended; {len(failed)} failed" + (": " + ", ".join(j.label for j in failed) if failed else ""))


if __name__ == "__main__":
    main()
