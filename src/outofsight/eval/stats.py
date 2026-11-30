"""Hierarchical bootstrap confidence intervals (resample training seeds, then eval episodes)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def bootstrap_ci(
    groups: Sequence[np.ndarray], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and (1 - alpha) CI of a metric measured on several seeds x several episodes.

    ``groups[i]`` holds per-episode values of training seed i. Each bootstrap sample draws
    seeds with replacement, then episodes with replacement within each drawn seed.
    """
    groups = [np.asarray(g, dtype=np.float64) for g in groups if len(g)]
    if not groups:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = float(np.mean([g.mean() for g in groups]))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        seeds = rng.integers(len(groups), size=len(groups))
        boots[b] = np.mean([groups[s][rng.integers(len(groups[s]), size=len(groups[s]))].mean() for s in seeds])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def bootstrap_diff_ci(
    a: Sequence[np.ndarray],
    b: Sequence[np.ndarray],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    same_models: bool = False,
    paired_episodes: bool = True,
) -> tuple[float, float, float]:
    """CI of mean(a) - mean(b) under the hierarchical bootstrap.

    - ``same_models``: a[i] and b[i] come from the same trained model (seed indices are shared).
    - ``paired_episodes``: a[i][j] and b[i][j] are the same evaluation episode (indices shared).

    Variant vs variant on one suite: independent models, paired episodes (the default).
    One model on two suites (e.g. two densities): same models, unpaired episodes.
    First vs last episode of the same rollouts: same models, paired episodes.
    """
    a = [np.asarray(x, dtype=np.float64) for x in a]
    b = [np.asarray(x, dtype=np.float64) for x in b]
    if paired_episodes and any(len(x) != len(a[0]) for x in a + b):
        raise ValueError("paired episodes need the same number of episodes everywhere")
    if same_models and len(a) != len(b):
        raise ValueError("same_models needs one group per seed on both sides")
    rng = np.random.default_rng(seed)
    point = float(np.mean([x.mean() for x in a]) - np.mean([x.mean() for x in b]))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        sa = rng.integers(len(a), size=len(a))
        sb = sa if same_models else rng.integers(len(b), size=len(b))
        if paired_episodes:
            ep = rng.integers(len(a[0]), size=len(a[0]))
            boots[i] = np.mean([a[s][ep].mean() for s in sa]) - np.mean([b[s][ep].mean() for s in sb])
        else:
            va = np.mean([a[s][rng.integers(len(a[s]), size=len(a[s]))].mean() for s in sa])
            vb = np.mean([b[s][rng.integers(len(b[s]), size=len(b[s]))].mean() for s in sb])
            boots[i] = va - vb
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)
