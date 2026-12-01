"""Generate notebooks/kaggle_main.ipynb (run: python notebooks/make_notebook.py)."""

import json
from pathlib import Path

REF = "v0.2.1-prereg"  # git tag of the pre-registered code; the main runs use exactly this version

MD_INTRO = f"""# Out of Sight: main experiments (Kaggle, 2x T4)

This notebook runs **every main experiment** of the paper and writes `results_main.zip`.

**Before you run it**
1. *Settings → Accelerator → GPU T4 x2*, and *Settings → Internet → On*.
2. Click **Save Version → Save & Run All (Commit)**. The notebook runs in the background, so you can close the tab.
3. When it finishes, open the version → *Output* → download `results_main.zip` (and `checkpoints_main.zip`).

The jobs are cached. If a session stops early, run it again and finished jobs are skipped.
Code version: `{REF}` (pre-registered; see README).
"""

CELLS = [
    ("markdown", MD_INTRO),
    (
        "code",
        f"""!nvidia-smi -L
!pip install -q "outofsight[torch] @ git+https://github.com/KvnFltr/out-of-sight@{REF}"
!oos --help | head -n 5""",
    ),
    (
        "code",
        """import os, subprocess, sys, time, shutil
CFG, WORK, RES = "main", "/kaggle/working/oos_work", "/kaggle/working/results"
BASE = ["oos", "--config", CFG, "--workdir", WORK, "--results", RES]
def run(*args, gpu=0):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    print("$", " ".join(BASE + list(args)), flush=True)
    subprocess.run(BASE + list(args), check=True, env=env)
t_start = time.time()
run("data")
run("train", "--what", "tokenizer")
run("suite", "--list")""",
    ),
    (
        "code",
        """# Two independent job queues, one per T4 (many small models: more throughput than DDP).
n_gpu = max(1, int(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")))
procs = []
for q in range(n_gpu):
    log = open(f"/kaggle/working/queue{q}.log", "w")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(q))
    deadline = str(t_start + 10.5 * 3600)  # Kaggle stops sessions at 12 h: leave time for figures and zips
    procs.append(subprocess.Popen(BASE + ["suite", "--queue", f"{q}/{n_gpu}", "--deadline", deadline], stdout=log, stderr=subprocess.STDOUT, env=env))
while any(p.poll() is None for p in procs):
    time.sleep(300)
    for q in range(n_gpu):
        tail = open(f"/kaggle/working/queue{q}.log").read().strip().splitlines()[-1:]
        print(f"[{(time.time() - t_start) / 3600:.2f} h] queue {q}: {tail}", flush=True)
print("exit codes:", [p.returncode for p in procs])
assert all(p.returncode == 0 for p in procs), "a queue failed: see /kaggle/working/queue*.log"
""",
    ),
    (
        "code",
        """run("eval", "--what", "reference")
run("eval", "--what", "cost")
run("figures")
run("suite", "--list")
print(open(f"{RES}/table.md").read())
print(f"total wall-clock: {(time.time() - t_start) / 3600:.2f} h")""",
    ),
    (
        "code",
        """for q in range(2):
    if os.path.exists(f"/kaggle/working/queue{q}.log"):
        shutil.copy(f"/kaggle/working/queue{q}.log", f"{RES}/queue{q}.log")
shutil.make_archive("/kaggle/working/results_main", "zip", RES)
shutil.make_archive("/kaggle/working/checkpoints_main", "zip", f"{WORK}/ckpt")
print(os.listdir("/kaggle/working"))""",
    ),
]


def main() -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
        },
        "cells": [],
    }
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"c{i}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        nb["cells"].append(cell)
    out = Path(__file__).with_name("kaggle_main.ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
