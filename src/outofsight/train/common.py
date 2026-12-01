"""Shared training utilities: seeding, accelerate setup, a generic fit loop, checkpoints, paths."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from torch import Tensor


@dataclass
class Paths:
    work: Path
    results: Path

    @property
    def data(self) -> Path:
        return self.work / "data"

    @property
    def ckpt(self) -> Path:
        return self.work / "ckpt"

    @property
    def cache(self) -> Path:
        return self.work / "cache"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


_ACCELERATOR: Accelerator | None = None


def get_accelerator() -> Accelerator:
    """One process-wide Accelerator (DDP under ``accelerate launch``, fp16 autocast on CUDA)."""
    global _ACCELERATOR
    if _ACCELERATOR is None:
        cuda = torch.cuda.is_available()
        _ACCELERATOR = Accelerator(mixed_precision="fp16" if cuda else "no", cpu=not cuda)
    return _ACCELERATOR


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


def fit(
    model: nn.Module,
    batch_fn: Callable[[int], Sequence[Tensor]],
    loss_fn: Callable[[nn.Module, Sequence[Tensor]], Tensor],
    *,
    steps: int,
    lr: float,
    warmup: int = 100,
    weight_decay: float = 0.05,
    log_path: Path | None = None,
    log_every: int = 50,
    tag: str = "",
) -> tuple[nn.Module, dict[str, Any]]:
    """AdamW + warmup/cosine, grad clipping, fp16 on GPU, jsonl logging. Returns unwrapped model."""
    acc = get_accelerator()
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )
    model, opt = acc.prepare(model, opt)
    model.train()
    log_f = open(log_path, "w", encoding="utf-8") if (log_path and acc.is_main_process) else None
    t0, running, n_run, last = time.time(), 0.0, 0, float("nan")
    pool = ThreadPoolExecutor(max_workers=1)  # build batch step+1 on the CPU while the GPU trains on step
    pending = pool.submit(batch_fn, 0)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, warmup, lr)
        cpu_batch = pending.result()
        if step + 1 < steps:
            pending = pool.submit(batch_fn, step + 1)
        batch = [b.to(acc.device, non_blocking=True) for b in cpu_batch]
        with acc.autocast():
            loss = loss_fn(model, batch)
        acc.backward(loss)
        acc.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        running, n_run = running + loss.item(), n_run + 1
        if (step + 1) % log_every == 0 or step == steps - 1:
            last = running / n_run
            rec = {"step": step + 1, "loss": last, "lr": opt.param_groups[0]["lr"], "elapsed_s": time.time() - t0}
            if log_f:
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
            if acc.is_main_process and ((step + 1) % (log_every * 10) == 0 or step == steps - 1):
                print(f"[{tag}] step {step + 1}/{steps} loss {last:.4f} ({rec['elapsed_s']:.0f}s)", flush=True)
            running, n_run = 0.0, 0
    pool.shutdown()
    if log_f:
        log_f.close()
    elapsed = time.time() - t0
    model = acc.unwrap_model(model).eval()
    acc.free_memory()  # drop the accelerator's references so many jobs can run in one process
    return model, {"train_time_s": elapsed, "steps_per_s": steps / max(elapsed, 1e-9), "final_loss": last}


def save_ckpt(path: Path, model: nn.Module, meta: dict[str, Any]) -> None:
    if get_accelerator().is_main_process:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_ckpt(path: Path, model: nn.Module) -> dict[str, Any]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(blob["state_dict"])
    return blob["meta"]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")
