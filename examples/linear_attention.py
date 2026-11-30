"""Add your own memory module: causal linear attention in ~30 lines (see docs/add_memory_module.md).

oos --plugin examples/linear_attention.py --config pilot train --variant linattn
oos --plugin examples/linear_attention.py --config pilot eval --what permanence --variant linattn
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from outofsight.models import LayerStack, MemoryConfig, register_memory


class CausalLinearAttention(nn.Module):
    """out_t = phi(q_t) S_t / phi(q_t) z_t with S_t = sum_{s<=t} phi(k_s) v_s^T: a fixed-size state."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.h, self.dh = n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None = None, mask: torch.Tensor | None = None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).float().view(B, T, 3, self.h, self.dh).unbind(2)
        q, k = F.elu(q) + 1, F.elu(k) + 1  # positive feature map
        state = torch.einsum("bthd,bthe->bthde", k, v).cumsum(1)  # running sum of k v^T (causal)
        norm = torch.einsum("bthd,bthd->bth", q, k.cumsum(1)).unsqueeze(-1)
        out = torch.einsum("bthd,bthde->bthe", q, state) / (norm + 1e-6)
        return self.proj(out.reshape(B, T, D).to(x.dtype))


@register_memory("linattn")
def build_linear_attention(cfg: MemoryConfig) -> nn.Module:
    return LayerStack(cfg, [CausalLinearAttention(cfg.d_model, cfg.n_heads) for _ in range(cfg.n_layers)])
