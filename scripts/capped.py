"""Run a script with its GPU memory capped at $GPU_MEM_GB (run_local.py starts every job this way).

On Windows the driver does not fail an allocation that exceeds the card: it spills into system RAM.
The job then crawls instead of erroring, and a GPU that also drives a display starves the desktop. Under a cap,
PyTorch frees its cache and then raises out-of-memory, as on a cluster GPU of that size. The
online tunes already skip such trials.

  GPU_MEM_GB=44 python scripts/capped.py train.py <train.py args>
"""
import os
import runpy
import sys

import torch

cap = float(os.environ.get("GPU_MEM_GB", "0"))
if cap > 0 and torch.cuda.is_available():
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), 0)
    print(f"[capped] GPU memory limited to {cap:.0f} of {total:.0f} GB", flush=True)

script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(os.path.abspath(script))
runpy.run_path(script, run_name="__main__")
