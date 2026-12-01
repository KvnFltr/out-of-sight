import gymnasium as gym
import numpy as np
import pytest

import outofsight.env  # noqa: F401  (registers the gym ids)
from outofsight.config import load_config
from outofsight.data.generate import world_split
from outofsight.env.darkroom import DarkRoomEnv, explorer_history, goal_split, optimal_return
from outofsight.env.trajectories import make_episode, scripted_revisit
from outofsight.env.world import (
    N_ACTIONS,
    NOOP,
    SHAPE_MASKS,
    VIEW_PX,
    World,
    in_view,
    random_world,
)


def test_render_shape_and_determinism():
    w1 = random_world(np.random.default_rng(0), 20, 0.1)
    w2 = random_world(np.random.default_rng(0), 20, 0.1)
    pos = np.array([[3, 4], [10, 10], [0, 19]])
    f1, f2 = w1.render(pos), w2.render(pos)
    assert f1.shape == (3, VIEW_PX, VIEW_PX, 3) and f1.dtype == np.uint8
    assert np.array_equal(f1, f2)


def test_shapes_are_distinct():
    flat = SHAPE_MASKS[:-1].reshape(len(SHAPE_MASKS) - 1, -1)
    assert len({m.tobytes() for m in flat}) == len(flat)


def test_object_rendered_in_its_cell():
    w = World(16, np.array([[5, 6, 7]]))
    ids = w.view_ids(np.array([5, 6]))[0]
    assert ids[4, 4] == 7 and (ids >= 0).sum() == 1


@pytest.mark.parametrize("gap", [1, 2, 7, 33, 200])
def test_scripted_revisit_has_exact_gap(gap):
    for seed in range(15):
        rng = np.random.default_rng(seed)
        size = 32
        target = (int(rng.integers(size)), int(rng.integers(size))) if seed > 2 else [(0, 0), (31, 31), (0, 31)][seed]
        pos, acts, t_leave, t_re = scripted_revisit(rng, size, target, gap, burn_in=4)
        vis = np.array([in_view(p, target) for p in pos])
        assert t_re - t_leave == gap and pos[t_re] == pos[t_leave - 1] and pos[t_re - 1] == pos[t_leave]
        assert all(p != pos[t_leave] for p in pos[t_leave + 1 : t_re - 1]) or gap == 2
        assert vis[:t_leave].all() and not vis[t_leave:t_re].any() and vis[t_re]
        for p, q, a in zip(pos[:-1], pos[1:], acts, strict=False):
            assert (p == q) == (a == NOOP)  # every move is effective


def test_make_episode_lengths():
    rng = np.random.default_rng(1)
    ep = make_episode(rng, 24, 0.08, 65, gap=20)
    assert len(ep.positions) == len(ep.actions) == 65 and ep.actions[-1] == NOOP
    ep2 = make_episode(rng, 24, 0.08, None, gap=20, tail=3)
    assert len(ep2.positions) == ep2.t_reappear + 4


def test_gym_env_and_ground_truth():
    env = gym.make("OutOfSight2D-v0", size=16, density=0.2)
    obs, info = env.reset(seed=0)
    assert obs.shape == (VIEW_PX, VIEW_PX, 3)
    for a in range(N_ACTIONS):
        obs, r, term, trunc, info = env.step(a)
    assert info["visible_objects"].shape[1] == 3


def test_splits_do_not_share_worlds():
    cfg = load_config("tiny")
    tr, va = world_split(cfg, "train", 6), world_split(cfg, "val", 6)
    sig = {e.world.objects.tobytes() for e in tr}
    assert not any(e.world.objects.tobytes() in sig for e in va)


def test_darkroom_goal_split_and_explorer_learns():
    train, test = goal_split(9, 16)
    assert len(set(train) & set(test)) == 0 and 40 not in set(train) | set(test) and len(train) + len(test) == 80
    first, last = [], []
    for g in test:
        h = explorer_history(np.random.default_rng(int(g)), 9, 20, int(g), 12)
        ret = h["rew"].reshape(12, 20).sum(1)
        first.append(ret[0])
        last.append(ret[-1])
        assert ret.max() <= optimal_return(9, 20, int(g))
    assert np.mean(last) > np.mean(first) + 5


def test_darkroom_env_reward():
    env = DarkRoomEnv(9, 20, goal=4 * 9 + 5)
    env.reset()
    _, r, _, _, _ = env.step(4)  # RIGHT onto the goal
    assert r == 1.0


def test_chained_revisits_are_valid_and_dense():
    rng = np.random.default_rng(4)
    ep = make_episode(rng, 24, 0.08, 129, chained=True)
    assert len(ep.positions) == len(ep.actions) == 129
    moves = list(zip(map(tuple, ep.positions[:-1]), map(tuple, ep.positions[1:]), ep.actions[:-1], strict=True))
    assert all((p == q) == (a == NOOP) for p, q, a in moves)
    seen, revisits = set(), 0
    for p in map(tuple, ep.positions):
        revisits += p in seen
        seen.add(p)
    assert revisits > 10
