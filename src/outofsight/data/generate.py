"""Dataset generation. Every episode is seeded by (split code, index): splits never share worlds.

Split codes: 0 train, 1 val, 2 gap suite, 3 density suite, 4 Dark-Room histories.
Dark-Room train and test *goals* are disjoint (``goal_split``), so in-context evaluation is
always on tasks the policy never saw.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..config import ExperimentCfg
from ..env.darkroom import explorer_history, goal_split
from ..env.trajectories import Episode, make_episode
from .store import save_episodes

SPLITS = {"train": 0, "val": 1, "gaps": 2, "density": 3, "darkroom": 4}


def world_split(cfg: ExperimentCfg, split: str, n: int, start: int = 0) -> list[Episode]:
    """Episodes ``start .. start + n - 1`` of a split; large pools are generated in parallel."""
    if n >= 2000 and start == 0 and (os.cpu_count() or 1) > 1:
        workers = os.cpu_count() or 1
        bounds = np.linspace(0, n, workers * 4 + 1).astype(int)
        with ProcessPoolExecutor(workers) as ex:
            starts, ends = bounds[:-1], bounds[1:]
            k = len(starts)
            parts = ex.map(
                world_split,
                [cfg] * k,
                [split] * k,
                [int(b - a) for a, b in zip(starts, ends, strict=True)],
                [int(a) for a in starts],
            )
            return [e for part in parts for e in part]
    d = cfg.data
    n_frames, max_gap = d.episode_len + 1, d.episode_len - d.burn_in - 10
    episodes = []
    for i in range(start, start + n):
        rng = np.random.default_rng([SPLITS[split], i])
        r = rng.random()
        if r < d.p_scripted:
            gap = int(round(np.exp(rng.uniform(np.log(2), np.log(max_gap)))))
            episodes.append(make_episode(rng, d.world_size, d.density, n_frames, gap, d.burn_in))
        elif r < d.p_scripted + d.p_chained:
            episodes.append(make_episode(rng, d.world_size, d.density, n_frames, chained=True))
        else:
            episodes.append(make_episode(rng, d.world_size, d.density, n_frames))
    return episodes


def gap_suite(cfg: ExperimentCfg) -> list[Episode]:
    d, e = cfg.data, cfg.eval
    return [
        make_episode(np.random.default_rng([SPLITS["gaps"], k, i]), d.world_size, d.density, None, k, d.burn_in)
        for k in e.gaps
        for i in range(e.n_episodes)
    ]


def density_suite(cfg: ExperimentCfg) -> tuple[list[Episode], np.ndarray]:
    d, e = cfg.data, cfg.eval
    eps, dens = [], []
    for rho in e.densities:
        for i in range(e.n_episodes):
            rng = np.random.default_rng([SPLITS["density"], int(round(rho * 1000)), i])
            eps.append(make_episode(rng, d.world_size, rho, None, e.density_gap, d.burn_in))
            dens.append(rho)
    return eps, np.array(dens)


def darkroom_histories(cfg: ExperimentCfg) -> dict[str, np.ndarray]:
    dr = cfg.darkroom
    train_goals, test_goals = goal_split(dr.size, dr.n_test_goals)
    obs, act, rew, goals = [], [], [], []
    for g in train_goals:
        for j in range(dr.hist_per_goal):
            h = explorer_history(
                np.random.default_rng([SPLITS["darkroom"], int(g), j]), dr.size, dr.horizon, int(g), dr.n_episodes
            )
            obs.append(h["obs"])
            act.append(h["act"])
            rew.append(h["rew"])
            goals.append(g)
    return {
        "obs": np.stack(obs).astype(np.int16),
        "act": np.stack(act).astype(np.int8),
        "rew": np.stack(rew).astype(np.int8),
        "goal": np.array(goals),
        "test_goals": test_goals,
        "train_goals": train_goals,
    }


def generate_all(cfg: ExperimentCfg, data_dir: Path, force: bool = False) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    jobs = {
        "train.npz": lambda: save_episodes(data_dir / "train.npz", world_split(cfg, "train", cfg.data.n_train)),
        "val.npz": lambda: save_episodes(data_dir / "val.npz", world_split(cfg, "val", cfg.data.n_val)),
        "test_gaps.npz": lambda: save_episodes(data_dir / "test_gaps.npz", gap_suite(cfg)),
        "test_density.npz": lambda: (lambda eps, dens: save_episodes(data_dir / "test_density.npz", eps, density=dens))(
            *density_suite(cfg)
        ),
        "darkroom.npz": lambda: np.savez_compressed(data_dir / "darkroom.npz", **darkroom_histories(cfg)),
    }
    for name, job in jobs.items():
        if force or not (data_dir / name).exists():
            print(f"[data] generating {name}", flush=True)
            job()
