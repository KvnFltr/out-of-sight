"""Training pipelines: tokenizer (+ probe + latent cache), world models and in-context policies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..config import ExperimentCfg, to_dict
from ..data.store import EpisodeStore
from ..models.memory import parse_variant
from ..models.nets import (
    CellProbe,
    ConvAutoencoder,
    ICLPolicy,
    WorldModel,
    count_params,
    frames_to_tensor,
    policy_inputs,
    revealed_cells,
)
from .common import Paths, fit, get_accelerator, load_ckpt, save_ckpt, seed_everything

LATENT_SPLITS = ("train", "val", "test_gaps", "test_density")


def model_kwargs(cfg: ExperimentCfg) -> dict[str, Any]:
    m = cfg.model
    return {
        "d_model": m.d_model,
        "n_layers": m.n_layers,
        "n_heads": m.n_heads,
        "local_window": m.local_window,
        "mem_tokens": m.mem_tokens,
        "topk": m.topk,
        "ssm_expand": m.ssm_expand,
    }


# ----------------------------------------------------------------------------- tokenizer


def train_tokenizer(cfg: ExperimentCfg, paths: Paths, seed: int = 0) -> None:
    """Train the frozen frame tokenizer and the frozen probe, then cache latents of every split."""
    tc, acc = cfg.tokenizer, get_accelerator()
    seed_everything(seed)
    store = EpisodeStore(paths.data / "train.npz")
    rng = np.random.default_rng([100, seed, acc.process_index])
    ae = ConvAutoencoder(tc.channels, tc.width)

    def ae_batch(_: int) -> list[torch.Tensor]:
        return [frames_to_tensor(store.random_frames(rng, tc.batch)[0])]

    def ae_loss(m: torch.nn.Module, b: list[torch.Tensor]) -> torch.Tensor:
        return F.mse_loss(m(b[0]), b[0])

    paths.results.joinpath("runs", "tokenizer").mkdir(parents=True, exist_ok=True)
    ae, ae_stats = fit(
        ae,
        ae_batch,
        ae_loss,
        steps=tc.steps,
        lr=tc.lr,
        warmup=100,
        log_path=paths.results / "runs" / "tokenizer" / "train_log.jsonl",
        tag="tokenizer",
    )
    dev = acc.device
    with torch.no_grad():
        frames, _ = store.random_frames(np.random.default_rng([101, seed]), 4096)
        z = torch.cat([ae.encode(frames_to_tensor(frames[i : i + 512], dev)) for i in range(0, 4096, 512)])
        mean, std = z.mean(dim=(0, 2, 3)).cpu(), z.std(dim=(0, 2, 3)).cpu()

    probe = CellProbe(tc.channels)
    ae_frozen = ae.to(dev).eval()

    def probe_batch(_: int) -> list[torch.Tensor]:
        fr, lab = store.random_frames(rng, 256)
        with torch.no_grad():
            zz = ae_frozen.encode(frames_to_tensor(fr, dev)).float()
        return [zz, torch.as_tensor(lab)]

    def probe_loss(m: torch.nn.Module, b: list[torch.Tensor]) -> torch.Tensor:
        return F.cross_entropy(m(b[0]), b[1])

    probe, _ = fit(
        probe,
        probe_batch,
        probe_loss,
        steps=tc.probe_steps,
        lr=3e-3,
        warmup=50,
        log_path=paths.results / "runs" / "tokenizer" / "probe_log.jsonl",
        tag="probe",
    )
    meta = {
        "channels": tc.channels,
        "width": tc.width,
        "mean": mean.tolist(),
        "std": std.tolist(),
        **ae_stats,
        "n_params": count_params(ae),
    }
    save_ckpt(paths.ckpt / "tokenizer.pt", ae, meta)
    save_ckpt(paths.ckpt / "probe.pt", probe, {"channels": tc.channels})
    if acc.is_main_process:
        encode_splits(cfg, paths, ae.to(dev).eval())


def load_tokenizer(paths: Paths, device: torch.device | str) -> tuple[ConvAutoencoder, CellProbe, dict[str, Any]]:
    blob = torch.load(paths.ckpt / "tokenizer.pt", map_location="cpu", weights_only=False)
    meta = blob["meta"]
    ae = ConvAutoencoder(meta["channels"], meta["width"])
    ae.load_state_dict(blob["state_dict"])
    probe = CellProbe(meta["channels"])
    load_ckpt(paths.ckpt / "probe.pt", probe)
    return ae.to(device).eval(), probe.to(device).eval(), meta


@torch.no_grad()
def encode_splits(cfg: ExperimentCfg, paths: Paths, ae: ConvAutoencoder) -> None:
    dev = next(ae.parameters()).device
    paths.cache.mkdir(parents=True, exist_ok=True)
    for split in LATENT_SPLITS:
        store = EpisodeStore(paths.data / f"{split}.npz")
        out = np.lib.format.open_memmap(
            paths.cache / f"latents_{split}.npy",
            mode="w+",
            dtype=np.float16,
            shape=(len(store), store.max_len, cfg.tokenizer.channels, 8, 8),
        )
        labels = np.zeros((len(store), store.max_len, 8, 8), dtype=np.int8)
        for i in range(len(store)):
            out[i] = ae.encode(frames_to_tensor(store.frames(i), dev)).half().cpu().numpy()
            labels[i] = store.labels(i)
        out.flush()
        del out
        np.save(paths.cache / f"labels_{split}.npy", labels)
        print(f"[tokenizer] cached latents for {split} ({len(store)} episodes)", flush=True)


def load_latents(paths: Paths, split: str, meta: dict[str, Any]) -> np.ndarray:
    """Normalised float32 latents (N, L, C, 8, 8)."""
    z = np.load(paths.cache / f"latents_{split}.npy").astype(np.float32)
    mean = np.asarray(meta["mean"], np.float32)[None, None, :, None, None]
    std = np.asarray(meta["std"], np.float32)[None, None, :, None, None]
    return (z - mean) / std


# ----------------------------------------------------------------------------- world model


def build_world_model(cfg: ExperimentCfg, variant: str) -> WorldModel:
    return WorldModel(
        parse_variant(variant, **model_kwargs(cfg)), cfg.tokenizer.channels, head_width=cfg.model.head_width
    )


def train_world(cfg: ExperimentCfg, paths: Paths, variant: str, seed: int, job_id: str) -> dict[str, Any]:
    wc, acc = cfg.world, get_accelerator()
    seed_everything(seed)
    tok_meta = torch.load(paths.ckpt / "tokenizer.pt", map_location="cpu", weights_only=False)["meta"]
    lat = load_latents(paths, "train", tok_meta)
    actions = EpisodeStore(paths.data / "train.npz").actions
    has_obj = np.load(paths.cache / "labels_train.npy") > 0  # training-loss weighting only
    n = min(wc.n_train_episodes or len(lat), len(lat))
    model = build_world_model(cfg, variant)
    rng = np.random.default_rng([200, seed, acc.process_index])

    def batch_fn(_: int) -> list[torch.Tensor]:
        idx = rng.integers(n, size=wc.batch)
        return [torch.from_numpy(lat[idx]), torch.from_numpy(actions[idx]), torch.from_numpy(has_obj[idx])]

    def loss_fn(m: torch.nn.Module, b: list[torch.Tensor]) -> torch.Tensor:
        z, a, obj = b
        pred = m(z[:, :-1], a[:, :-1]).float()
        err = (pred - z[:, 1:]).pow(2).mean(dim=2)  # (B, T, 8, 8)
        rev = revealed_cells(a[:, :-1]).float()
        w = 1.0 + (wc.revealed_weight - 1.0) * rev * (1.0 + (wc.object_weight - 1.0) * obj[:, 1:].float())
        return (err * w).sum() / w.sum()

    run_dir = paths.results / "runs" / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    model, stats = fit(
        model,
        batch_fn,
        loss_fn,
        steps=wc.steps,
        lr=wc.lr,
        warmup=wc.warmup,
        weight_decay=wc.weight_decay,
        log_path=run_dir / "train_log.jsonl",
        log_every=wc.log_every,
        tag=job_id,
    )
    meta = {
        "variant": variant,
        "seed": seed,
        "n_params": count_params(model),
        "n_train_episodes": n,
        "config": to_dict(cfg),
        **stats,
    }
    save_ckpt(paths.ckpt / f"{job_id}.pt", model, meta)
    return meta


# ----------------------------------------------------------------------------- policy


def build_policy(cfg: ExperimentCfg, variant: str) -> ICLPolicy:
    dr = cfg.darkroom
    return ICLPolicy(parse_variant(variant, **model_kwargs(cfg)), dr.size * dr.size, dr.horizon)


def train_policy(cfg: ExperimentCfg, paths: Paths, variant: str, seed: int, job_id: str) -> dict[str, Any]:
    pc, acc = cfg.policy, get_accelerator()
    seed_everything(seed)
    with np.load(paths.data / "darkroom.npz") as f:
        obs, act, rew = (f[k].astype(np.int64) for k in ("obs", "act", "rew"))
    model = build_policy(cfg, variant)
    rng = np.random.default_rng([300, seed, acc.process_index])
    horizon = cfg.darkroom.horizon

    def batch_fn(_: int) -> list[torch.Tensor]:
        idx = rng.integers(len(obs), size=pc.batch)
        return [torch.from_numpy(obs[idx]), torch.from_numpy(act[idx]), torch.from_numpy(rew[idx])]

    def loss_fn(m: torch.nn.Module, b: list[torch.Tensor]) -> torch.Tensor:
        o, a, r = b
        pa, pr, st = policy_inputs(a, r, horizon)
        logits = m(o, pa, pr, st).float()
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), a.reshape(-1))

    run_dir = paths.results / "runs" / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    model, stats = fit(
        model,
        batch_fn,
        loss_fn,
        steps=pc.steps,
        lr=pc.lr,
        warmup=pc.warmup,
        weight_decay=pc.weight_decay,
        log_path=run_dir / "train_log.jsonl",
        log_every=pc.log_every,
        tag=job_id,
    )
    meta = {"variant": variant, "seed": seed, "n_params": count_params(model), "config": to_dict(cfg), **stats}
    save_ckpt(paths.ckpt / f"{job_id}.pt", model, meta)
    return meta


def ckpt_path(paths: Paths, job_id: str) -> Path:
    return paths.ckpt / f"{job_id}.pt"
