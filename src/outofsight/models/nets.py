"""Frame tokenizer (conv autoencoder), per-cell probe, latent world model and in-context policy."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from ..env.world import DOWN, LEFT, N_ACTIONS, N_IDS, RIGHT, UP, VIEW_CELLS
from .memory import MemoryConfig, RMSNorm, build_memory


def frames_to_tensor(frames: np.ndarray | Tensor, device: torch.device | str = "cpu") -> Tensor:
    """uint8 (..., 64, 64, 3) -> float (..., 3, 64, 64) in [0, 1]."""
    x = torch.as_tensor(frames, device=device).float().div_(255.0)
    return x.movedim(-1, -3)


def tensor_to_frames(x: Tensor) -> np.ndarray:
    return (x.movedim(-3, -1).clamp(0, 1) * 255.0 + 0.5).byte().cpu().numpy()


class ResBlock(nn.Module):  # kept for user extensions; unused by the default tokenizer
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(nn.GELU(), nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class ConvAutoencoder(nn.Module):
    """Cell-aligned patch autoencoder: 64x64x3 frame <-> (C, 8, 8) latent.

    A stride-8 convolution embeds each 8x8-pixel cell on its own, followed by 1x1 convs, so
    latent cell (i, j) encodes exactly world cell (i, j) and nothing else. Overlapping
    strided convs smear the 8-px shapes across neighbouring latents, which lowers the
    probe's ceiling on real frames (81% vs ~100% in our CPU check).
    """

    def __init__(self, latent_channels: int = 8, width: int = 64):
        super().__init__()
        h = 4 * width
        self.encoder = nn.Sequential(
            nn.Conv2d(3, h, 8, 8),
            nn.GELU(),
            nn.Conv2d(h, h, 1),
            nn.GELU(),
            nn.Conv2d(h, latent_channels, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, h, 1),
            nn.GELU(),
            nn.Conv2d(h, h, 1),
            nn.GELU(),
            nn.ConvTranspose2d(h, 3, 8, 8),
        )

    def encode(self, x: Tensor) -> Tensor:
        return self.encoder(x)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))


class CellProbe(nn.Module):
    """Per-cell classifier on latents: (B, C, 8, 8) -> (B, 1 + N_IDS, 8, 8); class 0 = no object."""

    def __init__(self, latent_channels: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(latent_channels, hidden, 1), nn.GELU(), nn.Conv2d(hidden, 1 + N_IDS, 1))

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z)


def revealed_cells(actions: Tensor) -> Tensor:
    """bool (..., 8, 8) [cy, cx]: view cells newly revealed by each action (memory-relevant)."""
    m = torch.zeros(*actions.shape, VIEW_CELLS, VIEW_CELLS, dtype=torch.bool, device=actions.device)
    m[..., 0, :] |= (actions == UP)[..., None]
    m[..., -1, :] |= (actions == DOWN)[..., None]
    m[..., :, 0] |= (actions == LEFT)[..., None]
    m[..., :, -1] |= (actions == RIGHT)[..., None]
    return m


class WorldModel(nn.Module):
    """Action-conditioned latent dynamics: (z_<=t, a_<=t) -> z_{t+1}, one token per frame."""

    def __init__(self, mem: MemoryConfig, latent_channels: int, n_actions: int = N_ACTIONS):
        super().__init__()
        d, self.latent_dim = mem.d_model, latent_channels * VIEW_CELLS * VIEW_CELLS
        self.mem = mem
        self.inp = nn.Linear(self.latent_dim, d)
        self.act = nn.Embedding(n_actions, d)
        self.backbone = build_memory(mem)
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, self.latent_dim)

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        h = self.inp(z.flatten(2)) + self.act(a)
        return self.head(self.norm(self.backbone(h))).view_as(z)


class ICLPolicy(nn.Module):
    """Algorithm-Distillation policy over (obs, previous action, previous reward) histories."""

    def __init__(self, mem: MemoryConfig, n_obs: int, horizon: int, n_actions: int = N_ACTIONS):
        super().__init__()
        d = mem.d_model
        self.mem, self.n_actions = mem, n_actions
        self.obs = nn.Embedding(n_obs, d)
        self.prev_act = nn.Embedding(n_actions + 1, d)  # index n_actions = episode start
        self.prev_rew = nn.Embedding(2, d)
        self.step = nn.Embedding(horizon, d)
        self.backbone = build_memory(mem)
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, n_actions)

    def forward(self, obs: Tensor, prev_act: Tensor, prev_rew: Tensor, step: Tensor) -> Tensor:
        h = self.obs(obs) + self.prev_act(prev_act) + self.prev_rew(prev_rew) + self.step(step)
        return self.head(self.norm(self.backbone(h)))


def policy_inputs(act: Tensor, rew: Tensor, horizon: int, n_actions: int = N_ACTIONS) -> tuple[Tensor, Tensor, Tensor]:
    """Shift actions/rewards right by one step and reset them at every episode start."""
    T = act.shape[-1]
    step = torch.arange(T, device=act.device) % horizon
    start = step == 0
    prev_act = torch.roll(act, 1, dims=-1).masked_fill(start, n_actions)
    prev_rew = torch.roll(rew, 1, dims=-1).masked_fill(start, 0)
    return prev_act, prev_rew, step.expand_as(act)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
