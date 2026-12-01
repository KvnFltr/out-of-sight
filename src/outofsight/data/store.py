"""Compact episode storage: worlds + trajectories in .npz; frames are re-rendered on demand.

Rendering is a few vectorised numpy ops, so storing raw frames (12 KB each) is unnecessary.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..env.trajectories import Episode
from ..env.world import World, cell_labels
from .latents import frame_latents


def pack(episodes: list[Episode]) -> dict[str, np.ndarray]:
    n = len(episodes)
    lengths = np.array([len(e.positions) for e in episodes], np.int64)
    max_len, max_obj = int(lengths.max()), max(len(e.world.objects) for e in episodes)
    positions = np.zeros((n, max_len, 2), np.int16)
    actions = np.zeros((n, max_len), np.int8)
    objects = np.full((n, max(max_obj, 1), 3), -1, np.int16)
    for i, e in enumerate(episodes):
        L = len(e.positions)
        positions[i, :L], positions[i, L:] = e.positions, e.positions[-1]
        actions[i, :L] = e.actions
        objects[i, : len(e.world.objects)] = e.world.objects
    return {
        "positions": positions,
        "actions": actions,
        "lengths": lengths,
        "objects": objects,
        "n_objects": np.array([len(e.world.objects) for e in episodes], np.int64),
        "world_size": np.array(episodes[0].world.size),
        "target": np.stack([e.target for e in episodes]),
        "gap": np.array([e.gap for e in episodes]),
        "t_leave": np.array([e.t_leave for e in episodes]),
        "t_reappear": np.array([e.t_reappear for e in episodes]),
    }


def save_episodes(path: Path, episodes: list[Episode], **extra: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **pack(episodes), **extra)


class EpisodeStore:
    """Read access to a packed split: per-episode frames, probe labels and metadata."""

    def __init__(self, path: Path | str):
        with np.load(path) as f:
            self.arrays = {k: f[k] for k in f.files}
        a = self.arrays
        self.size = int(a["world_size"])
        self.positions, self.actions, self.lengths = a["positions"], a["actions"].astype(np.int64), a["lengths"]

    def __len__(self) -> int:
        return len(self.lengths)

    def world(self, i: int) -> World:
        """Built on demand: a pool of 10^5 worlds would not fit in memory as World objects."""
        a = self.arrays
        return World(self.size, a["objects"][i, : a["n_objects"][i]])

    def latents(self, i: int, table: np.ndarray, length: int | None = None) -> np.ndarray:
        """Exact tokenizer latents (L, C, 8, 8) via the per-cell lookup table (see data/latents.py)."""
        return frame_latents(self.world(i), self.positions[i, :length], table)

    @property
    def max_len(self) -> int:
        return int(self.positions.shape[1])

    def frames(self, i: int) -> np.ndarray:
        """uint8 (max_len, 64, 64, 3); frames past the episode end repeat the last frame."""
        return self.world(i).render(self.positions[i])

    def labels(self, i: int) -> np.ndarray:
        return cell_labels(self.world(i).view_ids(self.positions[i]))

    def random_frames(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        idx = rng.integers(len(self), size=n)
        ts = (rng.random(n) * self.lengths[idx]).astype(np.int64)
        frames = np.stack([self.world(i).render(self.positions[i, t])[0] for i, t in zip(idx, ts, strict=True)])
        labels = np.stack(
            [cell_labels(self.world(i).view_ids(self.positions[i, t]))[0] for i, t in zip(idx, ts, strict=True)]
        )
        return frames, labels

    def meta(self, key: str) -> np.ndarray:
        return self.arrays[key]
