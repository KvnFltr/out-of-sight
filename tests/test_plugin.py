from pathlib import Path

import torch

from outofsight.cli.main import load_plugin
from outofsight.models import build_memory, parse_variant


def test_example_plugin_registers_a_causal_memory():
    load_plugin(str(Path(__file__).parents[1] / "examples" / "linear_attention.py"))
    net = build_memory(parse_variant("linattn", d_model=32, n_layers=2, n_heads=2)).eval()
    x = torch.randn(2, 30, 32)
    x2 = x.clone()
    x2[:, 10] += 1.0
    y, y2 = net(x), net(x2)
    assert torch.allclose(y[:, :10], y2[:, :10], atol=1e-5) and not torch.allclose(y[:, -1], y2[:, -1])
