"""Trajectory generators: momentum random walks and controlled leave-and-return episodes.

A *revisit episode* places a target object, starts with it in view for ``burn_in`` steps,
walks out of view, wanders for exactly ``gap`` frames with the target out of view, and
comes back through the cell it left by (``gate``, never visited in between) and steps onto
the last position that saw the target. The target re-enters the view at ``t_reappear``;
frame ``t_reappear - 1`` is identical to frame ``t_leave`` and frame ``t_reappear`` to frame
``t_leave - 1`` (the world is static): recognising the place lets a model recall what was
next to it. No path integration is needed. All generated moves are
effective (never blocked by the world edge), so actions determine the view shift.
"""

from __future__ import annotations

from collections import deque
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
    start: Pos | None = None,
) -> tuple[list[Pos], list[int], int, int]:
    """Leave-and-return path with exactly ``gap`` out-of-view frames.

    Starts at ``start`` (which must see ``target``) or at a random position that sees it.
    Returns positions, actions, ``t_leave`` and ``t_reappear = t_leave + gap``.
    """
    if gap < 1:
        raise ValueError("gap must be >= 1")
    tx, ty = target
    lo_x, hi_x = max(tx - (VIEW_CELLS - 5), 0), min(tx + 4, size - 1)
    lo_y, hi_y = max(ty - (VIEW_CELLS - 5), 0), min(ty + 4, size - 1)
    pos: Pos = start or (int(rng.integers(lo_x, hi_x + 1)), int(rng.integers(lo_y, hi_y + 1)))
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

    home, gate = positions[t_leave - 1], positions[t_leave]  # last in-view and first out-of-view cells
    togo = _outside_distance(size, target, gate)
    for j in range(1, gap + 1):  # wander out of view; come back through `gate` and step onto `home`
        cands = []
        for b in valid_actions(pos, size):
            q = step_pos(pos, b, size)
            if j < gap - 1:
                ok = dist(q) >= 1 and q != gate and togo[q[1], q[0]] <= gap - 1 - j
            else:
                ok = q == (gate if j == gap - 1 else home)
            if ok:
                cands.append(b)
        prev = _choose(rng, cands, prev, p_keep, p_noop)
        push(prev)
    return positions, actions, t_leave, len(positions) - 1


def chained_revisits(
    rng: np.random.Generator, size: int, start: Pos, n_steps: int, max_gap: int, world: World | None = None
) -> tuple[list[Pos], list[int]]:
    """Back-to-back leave-and-return excursions (dense memory signal for training).

    Each excursion picks a visible object (a random visible cell if none), leaves its view for
    a log-uniform gap and comes back to the last position that saw it.
    """
    positions, actions = [start], []
    while True:
        left = n_steps - len(actions)
        pos = positions[-1]
        if left < 12:
            more_pos, more_act = random_walk(rng, pos, left, size, prev=actions[-1] if actions else None)
            return positions + more_pos[1:], actions + more_act
        gap = int(round(np.exp(rng.uniform(0.0, np.log(max(min(max_gap, left - 10), 2))))))
        lo_x, hi_x = max(pos[0] - 4, 0), min(pos[0] + 3, size - 1)
        lo_y, hi_y = max(pos[1] - 4, 0), min(pos[1] + 3, size - 1)
        target = (int(rng.integers(lo_x, hi_x + 1)), int(rng.integers(lo_y, hi_y + 1)))
        if world is not None:
            ids = world.view_ids(np.array(pos))[0]
            cy, cx = np.nonzero(ids >= 0)
            if len(cx):
                j = int(rng.integers(len(cx)))
                target = (pos[0] + int(cx[j]) - 4, pos[1] + int(cy[j]) - 4)
        p, a, _, _ = scripted_revisit(rng, size, target, gap, burn_in=1, start=pos)
        if len(a) > left:  # did not fit: finish with a random walk
            more_pos, more_act = random_walk(rng, pos, left, size)
            return positions + more_pos[1:], actions + more_act
        positions, actions = positions + p[1:], actions + a


def _outside_distance(size: int, target: Pos, goal: Pos) -> np.ndarray:
    """D[y, x]: fewest moves from (x, y) to ``goal`` with every position on the way out of view."""
    far = np.iinfo(np.int64).max // 2
    D = np.full((size, size), far, dtype=np.int64)
    D[goal[1], goal[0]] = 0
    queue = deque([goal])
    while queue:
        p = queue.popleft()
        for a in (UP, DOWN, LEFT, RIGHT):
            q = step_pos(p, a, size)
            if q != p and D[q[1], q[0]] == far and region_distance(q, target, size) >= 1:
                D[q[1], q[0]] = D[p[1], p[0]] + 1
                queue.append(q)
    return D


def make_episode(
    rng: np.random.Generator,
    size: int,
    density: float,
    n_frames: int | None,
    gap: int | None = None,
    burn_in: int = 4,
    tail: int = 3,
    chained: bool = False,
) -> Episode:
    """A random-walk episode (``gap=None``; back-to-back revisits if ``chained``) or a revisit
    episode with a controlled gap.

    ``n_frames=None`` (revisit only) stops ``tail`` frames after the reappearance.
    """
    if gap is None:
        if n_frames is None:
            raise ValueError("random-walk episodes need n_frames")
        world = random_world(rng, size, density)
        start = (int(rng.integers(size)), int(rng.integers(size)))
        if chained:
            positions, actions = chained_revisits(rng, size, start, n_frames - 1, max(n_frames - 12, 2), world)
        else:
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
