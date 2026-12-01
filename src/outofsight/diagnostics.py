"""Reproducible diagnostics reported in the paper (``oos diagnose``).

memorization: train the same world model on a small and on the full pool of training worlds,
then measure recall at the reappearance frame on *training* revisit episodes and on held-out
test episodes. A model that stores worlds in its weights scores high on the former only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .config import ExperimentCfg, apply_overrides
from .data.store import EpisodeStore
from .train.common import Paths, get_accelerator, load_ckpt, write_json
from .train.pipelines import LatentSource, build_world_model, ckpt_path, load_tokenizer, train_world


@torch.no_grad()
def recall_on(
    store: EpisodeStore,
    model: torch.nn.Module,
    source: LatentSource,
    probe: torch.nn.Module,
    idx: list[int],
    device: torch.device,
) -> dict[str, float]:
    mean = torch.as_tensor(source.mean, device=device)
    std = torch.as_tensor(source.std, device=device)
    ok, mse_r = [], []
    for i in idx:
        L, tr = int(store.lengths[i]), int(store.meta("t_reappear")[i])
        z = torch.from_numpy(source.batch(store, np.array([i]), L)).to(device)
        a = torch.from_numpy(store.actions[i : i + 1, :L]).to(device)
        pred = model(z, a)[0]
        tx, ty, tid = store.meta("target")[i]
        px, py = store.positions[i, tr]
        cls = probe(pred[tr - 1 : tr] * std + mean).argmax(1)[0]
        ok.append(int(cls[ty - py + 4, tx - px + 4]) == tid + 1)
        mse_r.append(float((pred[tr - 1] - z[0, tr]).pow(2).mean()))
    return {"recall": float(np.mean(ok)), "latent_mse_at_reappearance": float(np.mean(mse_r)), "n": len(idx)}


def memorization(
    cfg: ExperimentCfg, paths: Paths, small: int = 600, variant: str = "attn64", max_gap: int = 32, n_eval: int = 96
) -> dict[str, Any]:
    dev = get_accelerator().device
    _, probe, meta = load_tokenizer(paths, dev)
    source = LatentSource(paths, meta)
    train, test = EpisodeStore(paths.data / "train.npz"), EpisodeStore(paths.data / "test_gaps.npz")
    out: dict[str, Any] = {"variant": variant, "max_gap": max_gap, "pools": {}}
    for n in (small, len(train)):
        job = f"world-{variant}-pool{n}-s0"
        c = apply_overrides(cfg, {"world.n_train_episodes": n})
        if not ckpt_path(paths, job).exists():
            train_world(c, paths, variant, 0, job)
        model = build_world_model(c, variant)
        load_ckpt(ckpt_path(paths, job), model)
        model = model.to(dev).eval()
        seen = [i for i in range(n) if 2 <= train.meta("gap")[i] <= max_gap][:n_eval]
        held = [i for i in range(len(test)) if 2 <= test.meta("gap")[i] <= max_gap][:n_eval]
        out["pools"][str(n)] = {
            "train_worlds": n,
            "epochs": c.world.steps * c.world.batch / n,
            "train": recall_on(train, model, source, probe, seen, dev),
            "test": recall_on(test, model, source, probe, held, dev),
        }
        print(f"[diagnose] pool {n}: {out['pools'][str(n)]}", flush=True)
    write_json(paths.results / "diagnostics" / "memorization.json", out)
    return out
