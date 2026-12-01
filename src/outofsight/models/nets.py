"""Frame tokenizer (conv autoencoder), per-cell probe, latent world model and in-context policy."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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


class FiLMConvHead(nn.Module):
    """Local next-frame head on the 8x8 cell grid; the action modulates features (FiLM)."""

    def __init__(self, in_ch: int, out_ch: int, hidden: int, n_actions: int):
        super().__init__()
        self.c1 = nn.Conv2d(in_ch, hidden, 3, padding=1)
        self.c2 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.c3 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.out = nn.Conv2d(hidden, out_ch, 1)
        self.film = nn.Embedding(n_actions, 4 * hidden)
        nn.init.zeros_(self.film.weight)

    def forward(self, x: Tensor, a: Tensor) -> Tensor:
        g1, b1, g2, b2 = self.film(a)[:, :, None, None].chunk(4, dim=1)
        h = F.gelu(self.c1(x) * (1 + g1) + b1)
        h = F.gelu(self.c2(h) * (1 + g2) + b2)
        return self.out(F.gelu(self.c3(h)))


class WorldModel(nn.Module):
    """Action-conditioned latent dynamics: (z_<=t, a_<=t) -> z_{t+1}.

    Each frame is one token for the memory backbone (frames t and t-1 stacked, as in DQN),
    and the backbone is the **only** path for information from frames before t-1. A small
    FiLM conv head then predicts every cell of z_{t+1} from the current frame's cells plus
    a spatial read-out of the backbone state. The head handles the local, action-dependent
    shift; content that re-enters the view has to come from memory. With ``attn1`` the
    model sees only frames t and t-1 (no memory).
    """

    def __init__(
        self,
        mem: MemoryConfig,
        latent_channels: int,
        n_actions: int = N_ACTIONS,
        map_channels: int = 16,
        head_width: int = 64,
    ):
        super().__init__()
        d, c = mem.d_model, latent_channels
        self.mem, self.map_channels = mem, map_channels
        self.inp = nn.Linear(c * VIEW_CELLS * VIEW_CELLS, d)
        self.inp_prev = nn.Linear(c * VIEW_CELLS * VIEW_CELLS, d)  # frame stacking: token t also sees frame t-1
        self.act = nn.Embedding(n_actions, d)
        self.backbone = build_memory(mem)
        self.norm = RMSNorm(d)
        self.to_map = nn.Linear(d, map_channels * VIEW_CELLS * VIEW_CELLS)
        self.head = FiLMConvHead(c + map_channels, c, head_width, n_actions)

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        B, T = a.shape
        prev = torch.cat([z[:, :1], z[:, :-1]], dim=1)
        tok = self.inp(z.flatten(2)) + self.inp_prev(prev.flatten(2)) + self.act(a)
        h = self.norm(self.backbone(tok))
        m = self.to_map(h).view(B * T, self.map_channels, VIEW_CELLS, VIEW_CELLS)
        x = torch.cat([z.flatten(0, 1).to(m.dtype), m], dim=1)
        return self.head(x, a.flatten()).view_as(z)


class ICLPolicy(nn.Module):
    """Algorithm-Distillation policy over (obs, previous action, previous reward) histories."""

    def __init__(self, mem: MemoryConfig, n_obs: int, horizon: int, n_actions: int = N_ACTIONS):
        super().__init__()
        d = mem.d_model
        self.mem, self.n_actions = mem, n_actions
        self.size = int(round(n_obs**0.5))
        self.obs = nn.Embedding(n_obs, d)
        self.obs_x = nn.Embedding(self.size, d)  # factorised position: generalises to unseen goals
        self.obs_y = nn.Embedding(self.size, d)
        self.prev_act = nn.Embedding(n_actions + 1, d)  # index n_actions = episode start
        self.prev_rew = nn.Embedding(2, d)
        self.step = nn.Embedding(horizon, d)
        self.backbone = build_memory(mem)
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, n_actions)

    def forward(self, obs: Tensor, prev_act: Tensor, prev_rew: Tensor, step: Tensor) -> Tensor:
        pos = self.obs(obs) + self.obs_x(obs % self.size) + self.obs_y(obs // self.size)
        h = pos + self.prev_act(prev_act) + self.prev_rew(prev_rew) + self.step(step)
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
