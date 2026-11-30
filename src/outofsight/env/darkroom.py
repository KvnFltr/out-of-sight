"""Dark-Room in-context RL task (cf. Algorithm Distillation, Laskin et al. 2022).

A ``size x size`` room; the agent starts in the centre and observes only its own cell.
A hidden goal cell gives reward 1 at every step the agent is on it. Each task = one goal.
The *Explorer* is the source learning algorithm whose cross-episode learning histories we
distil: it sweeps unvisited cells until it finds the goal, then exploits it with noise that
decays across episodes. It is sample-efficient by design, so histories show learning within
a handful of episodes and a policy must remember earlier episodes to reproduce it.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from .world import N_ACTIONS, NOOP, step_pos, valid_actions


def goal_split(size: int, n_test: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint train / test goal cells (flat indices), the start cell excluded."""
    start = (size // 2) * size + size // 2
    cells = np.array([c for c in range(size * size) if c != start])
    perm = np.random.default_rng([7, seed]).permutation(cells)
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


def optimal_return(size: int, horizon: int, goal: int) -> float:
    c = size // 2
    d = abs(goal % size - c) + abs(goal // size - c)
    return float(max(horizon - d + 1, 0))


class DarkRoomEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, size: int = 9, horizon: int = 20, goal: int | None = None):
        self.size, self.horizon, self.goal = size, horizon, goal
        self.observation_space = gym.spaces.Discrete(size * size)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.pos, self.t = (size // 2, size // 2), 0

    def _obs(self) -> int:
        return self.pos[1] * self.size + self.pos[0]

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}
        if "goal" in options:
            self.goal = int(options["goal"])
        if self.goal is None:
            self.goal = int(self.np_random.integers(self.size * self.size))
        self.pos, self.t = (self.size // 2, self.size // 2), 0
        return self._obs(), {}

    def step(self, action: int):
        self.pos = step_pos(self.pos, int(action), self.size)
        self.t += 1
        reward = float(self._obs() == self.goal)
        return self._obs(), reward, False, self.t >= self.horizon, {}


class Explorer:
    """Source learning algorithm: systematic novelty search, then noisy exploitation."""

    def __init__(
        self,
        size: int,
        rng: np.random.Generator,
        eps_explore: float = 0.1,
        eps_exploit: float = 0.3,
        decay: float = 0.5,
    ):
        self.size, self.rng = size, rng
        self.eps_explore, self.eps_exploit, self.decay = eps_explore, eps_exploit, decay
        self.visited = np.zeros((size, size), dtype=bool)
        self.goal: tuple[int, int] | None = None
        self.n_exploit = 0

    def begin_episode(self, pos: tuple[int, int]) -> None:
        if self.goal is not None:
            self.n_exploit += 1
        self.visited[pos[1], pos[0]] = True

    def _toward(self, pos: tuple[int, int], tgt: tuple[int, int]) -> int:
        moves = [
            a
            for a in valid_actions(pos, self.size)
            if a != NOOP
            and abs(step_pos(pos, a, self.size)[0] - tgt[0]) + abs(step_pos(pos, a, self.size)[1] - tgt[1])
            < abs(pos[0] - tgt[0]) + abs(pos[1] - tgt[1])
        ]
        return int(moves[self.rng.integers(len(moves))]) if moves else NOOP

    def act(self, pos: tuple[int, int]) -> int:
        if self.goal is not None:
            eps = self.eps_exploit * self.decay ** max(self.n_exploit - 1, 0)
            if self.rng.random() < eps:
                return int(self.rng.integers(N_ACTIONS))
            return NOOP if pos == self.goal else self._toward(pos, self.goal)
        if self.rng.random() < self.eps_explore:
            return int(self.rng.integers(N_ACTIONS))
        ys, xs = np.nonzero(~self.visited)
        if len(xs) == 0:
            return int(self.rng.integers(N_ACTIONS))
        d = np.abs(xs - pos[0]) + np.abs(ys - pos[1])
        best = np.flatnonzero(d == d.min())
        i = best[self.rng.integers(len(best))]
        return self._toward(pos, (int(xs[i]), int(ys[i])))

    def observe(self, next_pos: tuple[int, int], reward: float) -> None:
        self.visited[next_pos[1], next_pos[0]] = True
        if reward > 0:
            self.goal = next_pos


def explorer_history(
    rng: np.random.Generator, size: int, horizon: int, goal: int, n_episodes: int
) -> dict[str, np.ndarray]:
    """One cross-episode learning history: obs, act, rew arrays of length n_episodes*horizon."""
    env = DarkRoomEnv(size, horizon, goal)
    agent = Explorer(size, rng)
    obs, act, rew = [], [], []
    for _ in range(n_episodes):
        o, _ = env.reset(options={"goal": goal})
        agent.begin_episode(env.pos)
        for _ in range(horizon):
            a = agent.act(env.pos)
            o2, r, _, _, _ = env.step(a)
            obs.append(o)
            act.append(a)
            rew.append(r)
            agent.observe(env.pos, r)
            o = o2
    return {"obs": np.array(obs, np.int64), "act": np.array(act, np.int64), "rew": np.array(rew, np.int64)}
