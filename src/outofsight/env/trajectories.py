"""Trajectory generators: momentum random walks and controlled leave-and-return episodes.

A *revisit episode* places a target object, starts with it in view for ``burn_in`` steps,
walks out of view, wanders for exactly ``gap`` frames with the target out of view, and
returns so that the target re-enters the view at frame ``t_reappear``. All generated moves
are effective (never blocked by the world edge), so actions determine the view shift.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .world import (
    DOWN,
    LEFT,
    N_IDS,
    NOOP,
    RIGHT,
    UP,
    VIEW_CELLS,
    World,
    random_world,
    region_distance,
    step_pos,
    valid_actions,
)

Pos = tuple[int, int]


@dataclass
class Episode:
    world: World
    positions: np.ndarray  # (L, 2) agent (x, y) at every frame
    actions: np.ndarray  # (L,) action taken after frame t; the last one is NOOP padding
    target: np.ndarray  # (3,) x, y, identity of the revisited object, or -1s
    gap: int = -1  # frames with the target out of view
    t_leave: int = -1  # first frame with the target out of view
    t_reappear: int = -1  # first frame with the target back in view


def _choose(rng: np.random.Generator, cands: list[int], prev: int | None, p_keep: float, p_noop: float) -> int:
    if prev is not None and prev != NOOP and prev in cands and rng.random() < p_keep:
        return prev
    moves = [c for c in cands if c != NOOP]
    if moves and (NOOP not in cands or rng.random() >= p_noop):
        return int(moves[rng.integers(len(moves))])
    return int(cands[rng.integers(len(cands))])


def random_walk(
    rng: np.random.Generator,
    start: Pos,
    n_steps: int,
    size: int,
    prev: int | None = None,
    p_keep: float = 0.85,
    p_noop: float = 0.05,
) -> tuple[list[Pos], list[int]]:
    """Momentum random walk: returns ``n_steps + 1`` positions and ``n_steps`` actions."""
    pos, positions, actions = start, [start], []
    for _ in range(n_steps):
        a = _choose(rng, valid_actions(pos, size), prev, p_keep, p_noop)
        pos = step_pos(pos, a, size)
        positions.append(pos)
        actions.append(a)
        prev = a
    return positions, actions


def scripted_revisit(
    rng: np.random.Generator,
    size: int,
    target: Pos,
    gap: int,
    burn_in: int = 4,
    p_keep: float = 0.85,
    p_noop: float = 0.05,
) -> tuple[list[Pos], list[int], int, int]:
    """Leave-and-return path with exactly ``gap`` out-of-view frames.

    Returns positions, actions, ``t_leave`` and ``t_reappear = t_leave + gap``.
    """
    if gap < 1:
        raise ValueError("gap must be >= 1")
    tx, ty = target
    lo_x, hi_x = max(tx - (VIEW_CELLS - 5), 0), min(tx + 4, size - 1)
    lo_y, hi_y = max(ty - (VIEW_CELLS - 5), 0), min(ty + 4, size - 1)
    pos: Pos = (int(rng.integers(lo_x, hi_x + 1)), int(rng.integers(lo_y, hi_y + 1)))
    positions, actions = [pos], []

    def push(a: int) -> None:
        nonlocal pos
        pos = step_pos(pos, a, size)
        positions.append(pos)
        actions.append(a)

    def dist(p: Pos) -> int:
        return region_distance(p, target, size)

    prev: int | None = None
    for _ in range(burn_in):  # look around with the target in view
        cands = [a for a in valid_actions(pos, size) if dist(step_pos(pos, a, size)) == 0]
        prev = _choose(rng, cands, prev, p_keep, p_noop)
        push(prev)

    options = []  # leave in a straight line along any unblocked direction
    for a in (UP, DOWN, LEFT, RIGHT):
        p, n = pos, 0
        while dist(p) == 0:
            q = step_pos(p, a, size)
            if q == p:
                break
            p, n = q, n + 1
        if dist(p) >= 1:
            options.append((a, n))
    a, n = options[rng.integers(len(options))]
    for _ in range(n):
        push(a)
    t_leave, prev = len(positions) - 1, a

    for j in range(1, gap + 1):  # wander out of view, return exactly at frame t_leave + gap
        cands = []
        for b in valid_actions(pos, size):
            d = dist(step_pos(pos, b, size))
            if (j < gap and 1 <= d <= gap - j) or (j == gap and d == 0):
                cands.append(b)
        prev = _choose(rng, cands, prev, p_keep, p_noop)
        push(prev)
    return positions, actions, t_leave, len(positions) - 1


def make_episode(
    rng: np.random.Generator,
    size: int,
    density: float,
    n_frames: int | None,
    gap: int | None = None,
    burn_in: int = 4,
    tail: int = 3,
) -> Episode:
    """A random-walk episode (``gap=None``) or a revisit episode with a controlled gap.

    ``n_frames=None`` (revisit only) stops ``tail`` frames after the reappearance.
    """
    if gap is None:
        if n_frames is None:
            raise ValueError("random-walk episodes need n_frames")
        world = random_world(rng, size, density)
        start = (int(rng.integers(size)), int(rng.integers(size)))
        positions, actions = random_walk(rng, start, n_frames - 1, size)
        return Episode(world, np.array(positions), np.array(actions + [NOOP]), np.full(3, -1))

    tx, ty, tid = int(rng.integers(size)), int(rng.integers(size)), int(rng.integers(N_IDS))
    world = random_world(rng, size, density, fixed=[(tx, ty, tid)])
    positions, actions, t_leave, t_re = scripted_revisit(rng, size, (tx, ty), gap, burn_in)
    extra = tail if n_frames is None else n_frames - len(positions)
    if extra < 0:
        raise ValueError(f"gap {gap} does not fit in {n_frames} frames")
    more_pos, more_act = random_walk(rng, positions[-1], extra, size, prev=actions[-1])
    positions, actions = positions + more_pos[1:], actions + more_act + [NOOP]
    return Episode(world, np.array(positions), np.array(actions), np.array([tx, ty, tid]), gap, t_leave, t_re)
