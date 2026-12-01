import pytest
import torch

from outofsight.env.world import DOWN, LEFT, NOOP, RIGHT, UP
from outofsight.models import (
    GatedLinearRNN,
    ICLPolicy,
    WorldModel,
    build_memory,
    count_params,
    parse_variant,
    policy_inputs,
    revealed_cells,
)

KW = {"d_model": 32, "n_layers": 2, "n_heads": 2, "local_window": 8, "mem_tokens": 2, "topk": 2}
VARIANTS = ["attn1", "attn8", "attn64", "memtok", "retrieval", "ssm", "hybrid"]


@pytest.mark.parametrize("variant", VARIANTS)
def test_backbone_is_causal(variant):
    torch.manual_seed(0)
    net = build_memory(parse_variant(variant, **KW)).eval()
    x = torch.randn(2, 40, 32)
    y = net(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    x2 = x.clone()
    x2[:, 23] += 1.0
    y2 = net(x2)
    assert torch.allclose(y[:, :23], y2[:, :23], atol=1e-5)
    assert not torch.allclose(y[:, 23:], y2[:, 23:], atol=1e-5)


@pytest.mark.parametrize(
    "variant,reaches", [("attn8", False), ("memtok", True), ("retrieval", True), ("ssm", True), ("hybrid", True)]
)
def test_long_range_path(variant, reaches):
    """Whether frame 0 can influence the output at frame 39 (beyond the local receptive field)."""
    torch.manual_seed(0)
    net = build_memory(parse_variant(variant, **dict(KW, topk=64))).eval()  # retrieve every far frame
    x = torch.randn(1, 40, 32)
    x2 = x.clone()
    x2[:, 0] += 3.0
    changed = not torch.allclose(net(x)[:, -1], net(x2)[:, -1], atol=1e-6)
    assert changed == reaches


def test_parameter_budget_is_matched():
    kw = dict(KW, d_model=128, n_layers=4)
    counts = {v: count_params(build_memory(parse_variant(v, **kw))) for v in VARIANTS}
    lo, hi = min(counts.values()), max(counts.values())
    assert hi / lo < 1.05, counts


def test_gated_rnn_matches_sequential_recurrence():
    torch.manual_seed(0)
    m = GatedLinearRNN(16, 1.0)
    x = torch.randn(2, 30, 16)
    k, v = m.in_proj(x).chunk(2, dim=-1)
    z = torch.sigmoid(k)
    g = torch.where(v >= 0, v + 0.5, torch.sigmoid(v))
    h, hs = torch.zeros(2, k.shape[-1]), []
    for t in range(30):
        h = (1 - z[:, t]) * h + z[:, t] * g[:, t]
        hs.append(h)
    ref = m.out_proj(torch.stack(hs, 1))
    assert torch.allclose(m(x), ref, atol=1e-4)


def test_world_model_and_policy_shapes():
    wm = WorldModel(parse_variant("hybrid", **KW), latent_channels=4)
    z, a = torch.randn(2, 20, 4, 8, 8), torch.randint(0, 5, (2, 20))
    assert wm(z, a).shape == z.shape
    pol = ICLPolicy(parse_variant("memtok", **KW), n_obs=25, horizon=6)
    act, rew = torch.randint(0, 5, (2, 18)), torch.randint(0, 2, (2, 18))
    pa, pr, st = policy_inputs(act, rew, 6)
    assert pol(torch.randint(0, 25, (2, 18)), pa, pr, st).shape == (2, 18, 5)
    assert (pa[:, ::6] == 5).all() and (pr[:, ::6] == 0).all() and torch.equal(pa[:, 1:6], act[:, :5])


def test_revealed_cells():
    m = revealed_cells(torch.tensor([UP, DOWN, LEFT, RIGHT, NOOP]))
    assert m[0, 0].all() and m[1, 7].all() and m[2, :, 0].all() and m[3, :, 7].all() and not m[4].any()
    assert m[:4].sum() == 32


@pytest.mark.parametrize("variant,uses_past", [("attn1", False), ("attn8", True), ("ssm", True)])
def test_world_model_memory_path(variant, uses_past):
    """Only the backbone carries the past: with attn1 the prediction at t ignores frames < t - 1."""
    torch.manual_seed(0)
    wm = WorldModel(parse_variant(variant, **KW), latent_channels=4).eval()
    z, a = torch.randn(1, 12, 4, 8, 8), torch.randint(0, 5, (1, 12))
    z2 = z.clone()
    z2[:, 5] += 1.0
    y, y2 = wm(z, a), wm(z2, a)
    assert torch.allclose(y[:, :5], y2[:, :5], atol=1e-5)  # causal
    assert torch.allclose(y[:, 7], y2[:, 7], atol=1e-5) != uses_past  # 2 frames later
