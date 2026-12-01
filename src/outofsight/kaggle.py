"""One-command runner for the main experiments on a Kaggle GPU session (``oos kaggle``).

data -> tokenizer -> one suite queue per GPU (subprocesses, CUDA_VISIBLE_DEVICES) with a
deadline -> reference returns -> cost -> figures -> results/ and checkpoint zips. Finished
jobs are cached, so rerunning after an interrupted session resumes where it stopped.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout
        return max(1, out.count("GPU "))
    except FileNotFoundError:
        return 1


def run_kaggle(base: list[str], results: Path, work: Path, hours: float = 10.5) -> None:
    """``base`` is the ``oos`` prefix with --config/--workdir/--results; ``hours``: no job starts after."""
    t0 = time.time()
    oos = [sys.executable, "-m", "outofsight.cli.main", *base]

    def run(*args: str, gpu: int = 0) -> None:
        print("$ oos", " ".join(args), flush=True)
        subprocess.run([*oos, *args], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))

    run("data")
    if not (work / "ckpt" / "latent_table.npy").exists():
        run("train", "--what", "tokenizer")
    n_gpu, deadline = _gpu_count(), str(t0 + hours * 3600)
    procs, logs = [], []
    for q in range(n_gpu):
        log = results / f"queue{q}.log"
        logs.append(log)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(q))
        cmd = [*oos, "suite", "--queue", f"{q}/{n_gpu}", "--deadline", deadline]
        procs.append(subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env))  # noqa: SIM115
    while any(p.poll() is None for p in procs):
        time.sleep(300)
        for log in logs:
            last = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
            print(f"[{(time.time() - t0) / 3600:.2f} h] {log.name}: {last}", flush=True)
    print("queue exit codes:", [p.returncode for p in procs], flush=True)
    for args in (("eval", "--what", "reference"), ("eval", "--what", "cost"), ("figures",), ("suite", "--list")):
        try:
            run(*args)
        except subprocess.CalledProcessError as err:  # keep going: partial results are still saved below
            print(f"[kaggle] step {args} failed: {err}", flush=True)
    out = results.parent
    shutil.make_archive(str(out / "results_main"), "zip", results)
    shutil.make_archive(str(out / "checkpoints_main"), "zip", work / "ckpt")
    print(
        f"[kaggle] done in {(time.time() - t0) / 3600:.2f} h; download results_main.zip from the Output tab", flush=True
    )
    if any(p.returncode != 0 for p in procs):
        raise SystemExit("a queue failed: see results/queue*.log")
