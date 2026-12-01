"""OutOfSight-2D: a procedural top-down world seen through a 64x64 egocentric window.

The world is a ``size x size`` grid. Each cell is empty floor or holds one static object
whose identity is a (shape, colour) pair. The agent sees an 8x8-cell window (8 px per
cell) and moves one cell per step. The floor colour is a smooth function of world
position, so *where* the agent is can be read from any frame, while *which objects sit
where* is random per world and has to be remembered once out of view.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np

CELL_PX = 8
VIEW_CELLS = 8
VIEW_PX = CELL_PX * VIEW_CELLS
AGENT_CELL = 4  # the agent sits at view cell (4, 4)
N_ACTIONS = 5
NOOP, UP, DOWN, LEFT, RIGHT = range(N_ACTIONS)
ACTION_DELTAS = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]], dtype=np.int64)  # (dx, dy)
N_SHAPES = 4
N_COLORS = 6
N_IDS = N_SHAPES * N_COLORS
EMPTY = -1
VOID = -2

COLORS = np.array(
    [
        [0.95, 0.15, 0.15],
        [0.15, 0.85, 0.20],
        [0.25, 0.40, 1.00],
        [0.95, 0.90, 0.10],
        [0.90, 0.20, 0.90],
        [0.10, 0.90, 0.90],
    ],
    dtype=np.float32,
)


def _shape_masks() -> np.ndarray:
    yy, xx = np.mgrid[0:CELL_PX, 0:CELL_PX]
    inner = (yy >= 1) & (yy <= 6) & (xx >= 1) & (xx <= 6)
    square = inner
    plus = inner & (((yy >= 3) & (yy <= 4)) | ((xx >= 3) & (xx <= 4)))
    diamond = (np.abs(xx - 3.5) + np.abs(yy - 3.5)) <= 3.0
    ring = inner & ~((yy >= 2) & (yy <= 5) & (xx >= 2) & (xx <= 5))
    blank = np.zeros_like(inner)
    return np.stack([square, plus, diamond, ring, blank])


SHAPE_MASKS = _shape_masks()  # (N_SHAPES + 1, 8, 8); the last mask is blank


def floor_colors(size: int) -> np.ndarray:
    """Per-cell floor colour (size, size, 3), indexed [y, x]; encodes world position."""
    ramp = np.linspace(0.0, 1.0, size, dtype=np.float32)
    out = np.empty((size, size, 3), dtype=np.float32)
    out[..., 0] = 0.10 + 0.30 * ramp[None, :]
    out[..., 1] = 0.10 + 0.30 * ramp[:, None]
    out[..., 2] = 0.30
    return out


_FLOORS: dict[int, np.ndarray] = {}


def padded_floor(size: int) -> np.ndarray:
    """Floor colours padded with black void, shared (read-only) by all worlds of one size."""
    if size not in _FLOORS:
        pad = VIEW_CELLS
        floor = np.zeros((size + 2 * pad, size + 2 * pad, 3), dtype=np.float32)
        floor[pad : pad + size, pad : pad + size] = floor_colors(size)
        floor.flags.writeable = False
        _FLOORS[size] = floor
    return _FLOORS[size]


def identity_of(shape: int, color: int) -> int:
    return shape * N_COLORS + color


@dataclass
class World:
    """A static world: grid size and an (N, 3) array of objects (x, y, identity)."""

    size: int
    objects: np.ndarray
    _ids: np.ndarray = field(init=False, repr=False)
    _floor: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.objects = np.asarray(self.objects, dtype=np.int64).reshape(-1, 3)
        pad, s = VIEW_CELLS, self.size
        ids = np.full((s + 2 * pad, s + 2 * pad), VOID, dtype=np.int64)
        ids[pad : pad + s, pad : pad + s] = EMPTY
        if len(self.objects):
            ids[self.objects[:, 1] + pad, self.objects[:, 0] + pad] = self.objects[:, 2]
        self._ids, self._floor = ids, padded_floor(s)

    def object_at(self, x: int, y: int) -> int:
        return int(self._ids[y + VIEW_CELLS, x + VIEW_CELLS])

    def _window(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(positions, dtype=np.int64).reshape(-1, 2)
        offs = np.arange(VIEW_CELLS)
        ix = p[:, 0, None] - AGENT_CELL + VIEW_CELLS + offs  # (T, 8)
        iy = p[:, 1, None] - AGENT_CELL + VIEW_CELLS + offs
        return iy[:, :, None], ix[:, None, :]

    def view_ids(self, positions: np.ndarray) -> np.ndarray:
        """Object identity (or EMPTY / VOID) of every view cell: (T, 8, 8) indexed [cy, cx]."""
        iy, ix = self._window(positions)
        return self._ids[iy, ix]

    def render(self, positions: np.ndarray) -> np.ndarray:
        """Render egocentric views for agent positions (T, 2) -> uint8 (T, 64, 64, 3)."""
        iy, ix = self._window(positions)
        ids = self._ids[iy, ix]
        floor = self._floor[iy, ix]  # (T, 8, 8, 3)
        is_obj = ids >= 0
        shape = np.where(is_obj, ids // N_COLORS, N_SHAPES)
        color = COLORS[np.where(is_obj, ids % N_COLORS, 0)]
        mask = SHAPE_MASKS[shape]  # (T, 8, 8, 8, 8): cy, cx, py, px
        img = np.where(mask[..., None], color[:, :, :, None, None, :], floor[:, :, :, None, None, :])
        img = img.transpose(0, 1, 3, 2, 4, 5).reshape(-1, VIEW_PX, VIEW_PX, 3)
        return (img * 255.0 + 0.5).astype(np.uint8)


def cell_labels(view_ids: np.ndarray) -> np.ndarray:
    """Map view identities to probe classes: 0 = no object, 1 + identity otherwise."""
    return np.where(view_ids >= 0, view_ids + 1, 0)


def random_world(
    rng: np.random.Generator,
    size: int,
    density: float,
    fixed: list[tuple[int, int, int]] | None = None,
) -> World:
    """Sample a world with ~``density`` objects per cell; ``fixed`` objects are placed first."""
    fixed = fixed or []
    taken = {y * size + x for x, y, _ in fixed}
    free = np.array([c for c in range(size * size) if c not in taken], dtype=np.int64)
    n = min(int(rng.binomial(size * size, density)), len(free))
    cells = rng.choice(free, size=n, replace=False)
    ids = rng.integers(0, N_IDS, size=n)
    objs = np.stack([cells % size, cells // size, ids], axis=1) if n else np.zeros((0, 3), np.int64)
    if fixed:
        objs = np.concatenate([np.asarray(fixed, dtype=np.int64).reshape(-1, 3), objs], axis=0)
    return World(size, objs)


def in_view(pos: tuple[int, int], target: tuple[int, int]) -> bool:
    cx = target[0] - pos[0] + AGENT_CELL
    cy = target[1] - pos[1] + AGENT_CELL
    return 0 <= cx < VIEW_CELLS and 0 <= cy < VIEW_CELLS


def view_cell(pos: tuple[int, int], target: tuple[int, int]) -> tuple[int, int]:
    """(cx, cy) of a world cell in the agent's view (may be outside [0, 8))."""
    return target[0] - pos[0] + AGENT_CELL, target[1] - pos[1] + AGENT_CELL


def region_distance(pos: tuple[int, int], target: tuple[int, int], size: int) -> int:
    """L1 distance from the agent to the set of in-bounds positions that see ``target``."""
    lo_x, hi_x = max(target[0] - (VIEW_CELLS - 1 - AGENT_CELL), 0), min(target[0] + AGENT_CELL, size - 1)
    lo_y, hi_y = max(target[1] - (VIEW_CELLS - 1 - AGENT_CELL), 0), min(target[1] + AGENT_CELL, size - 1)
    dx = max(0, lo_x - pos[0], pos[0] - hi_x)
    dy = max(0, lo_y - pos[1], pos[1] - hi_y)
    return int(dx + dy)


def step_pos(pos: tuple[int, int], action: int, size: int) -> tuple[int, int]:
    dx, dy = ACTION_DELTAS[action]
    return (min(max(pos[0] + int(dx), 0), size - 1), min(max(pos[1] + int(dy), 0), size - 1))


def valid_actions(pos: tuple[int, int], size: int) -> list[int]:
    """Actions that change position (or NOOP) without being blocked by the world edge."""
    return [a for a in range(N_ACTIONS) if a == NOOP or step_pos(pos, a, size) != pos]


class OutOfSight2DEnv(gym.Env):
    """Gymnasium env. ``info`` carries ground truth: agent position and visible objects."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, size: int = 32, density: float = 0.08, max_steps: int = 1024, render_mode: str | None = None):
        self.size, self.density, self.max_steps = size, density, max_steps
        self.render_mode = render_mode
        self.observation_space = gym.spaces.Box(0, 255, (VIEW_PX, VIEW_PX, 3), np.uint8)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.world: World | None = None
        self.pos = (0, 0)
        self.t = 0

    def _obs_info(self) -> tuple[np.ndarray, dict[str, Any]]:
        assert self.world is not None
        ids = self.world.view_ids(np.array(self.pos))[0]
        cy, cx = np.nonzero(ids >= 0)
        visible = np.stack([cx, cy, ids[cy, cx]], axis=1)
        obs = self.world.render(np.array(self.pos))[0]
        return obs, {"agent": self.pos, "visible_objects": visible, "t": self.t}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}
        self.world = options.get("world") or random_world(self.np_random, self.size, self.density)
        self.size = self.world.size
        start = options.get("start")
        if start is None:
            start = tuple(int(v) for v in self.np_random.integers(0, self.size, size=2))
        self.pos, self.t = (int(start[0]), int(start[1])), 0
        return self._obs_info()

    def step(self, action: int):
        self.pos = step_pos(self.pos, int(action), self.size)
        self.t += 1
        obs, info = self._obs_info()
        return obs, 0.0, False, self.t >= self.max_steps, info

    def render(self) -> np.ndarray:
        return self._obs_info()[0]
