"""Memory mechanisms behind one interface: a causal backbone mapping (B, T, D) -> (B, T, D).

All variants are pre-norm residual stacks with an FFN per layer and a "mixer" of matched
size (~4 d^2 parameters), so they differ only in how information flows through time:

- ``attn``      causal sliding-window attention with RoPE; window = ``context``.
                ``attn1`` sees only the current frame and is the no-memory control.
- ``memtok``    recurrent memory transformer: chunks of ``local_window`` frames plus
                ``mem_tokens`` read/write memory tokens carried across chunks (RMT-style).
- ``retrieval`` local-window attention; every other layer also attends to the ``topk``
                highest-scoring past frames outside the window (exact kNN over all past
                keys, content-only scores, Memorizing-Transformer style).
- ``ssm``       diagonal input-gated linear recurrence (minGRU / HGRN family) computed with
                a log-space parallel scan in plain PyTorch.
- ``hybrid``    alternating ``ssm`` and local-window attention layers.

New mechanisms plug in with ``@register_memory("name")`` (see docs/add_memory_module.md).
Every backbone processes the whole sequence at once and is exactly causal, so the same
module is used for training, long-sequence evaluation and step-by-step rollouts.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class MemoryConfig:
    kind: str = "attn"
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    context: int = 64  # attention window for kind="attn"
    local_window: int = 16  # local window / chunk for memtok, retrieval, hybrid
    mem_tokens: int = 8
    topk: int = 8
    ssm_expand: float = 4 / 3
    ffn_mult: int = 4

    @property
    def name(self) -> str:
        return f"attn{self.context}" if self.kind == "attn" else self.kind


def parse_variant(name: str, **model_kwargs: object) -> MemoryConfig:
    """'attn64' -> MemoryConfig(kind='attn', context=64); 'ssm' -> MemoryConfig(kind='ssm')."""
    if name.startswith("attn"):
        return MemoryConfig(kind="attn", context=int(name[4:]), **model_kwargs)  # type: ignore[arg-type]
    if name not in MEMORY_REGISTRY:
        raise KeyError(f"unknown memory variant {name!r}; known: attn<N>, {sorted(MEMORY_REGISTRY)}")
    return MemoryConfig(kind=name, **model_kwargs)  # type: ignore[arg-type]


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight).to(x.dtype)


def rope(pos: Tensor, dim: int, base: float = 10000.0) -> tuple[Tensor, Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32) / dim))
    ang = pos.float()[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


def band_mask(T: int, window: int, device: torch.device) -> Tensor:
    """bool (T, T): query t may see key s iff 0 <= t - s < window."""
    i = torch.arange(T, device=device)
    d = i[:, None] - i[None, :]
    return (d >= 0) & (d < window)


class Attention(nn.Module):
    """Multi-head attention with RoPE. Causal sliding window unless an explicit mask is given."""

    def __init__(self, d: int, n_heads: int, window: int | None = None):
        super().__init__()
        self.h, self.dh, self.window = n_heads, d // n_heads, window
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def _qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        return q, k, v

    def forward(self, x: Tensor, pos: Tensor | None = None, mask: Tensor | None = None) -> Tensor:
        B, T, D = x.shape
        q, k, v = self._qkv(x)
        cos, sin = rope(torch.arange(T, device=x.device) if pos is None else pos, self.dh)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if mask is None and (self.window is None or self.window >= T):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            if mask is None:
                mask = band_mask(T, self.window, x.device)  # type: ignore[arg-type]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(B, T, D))


class RetrievalAttention(Attention):
    """Local window attention + exact top-k retrieval of past frames beyond the window.

    Local scores use RoPE; retrieval scores are content-only, so retrieval does not depend on
    how far back a frame is (no positional extrapolation beyond the training length).
    """

    def __init__(self, d: int, n_heads: int, window: int, topk: int):
        super().__init__(d, n_heads, window)
        self.topk = topk

    def forward(self, x: Tensor, pos: Tensor | None = None, mask: Tensor | None = None) -> Tensor:
        B, T, D = x.shape
        q, k, v = self._qkv(x)
        cos, sin = rope(torch.arange(T, device=x.device), self.dh)
        scale = self.dh**-0.5
        local = band_mask(T, self.window, x.device)  # type: ignore[arg-type]
        scores = (apply_rope(q, cos, sin).float() @ apply_rope(k, cos, sin).float().transpose(-2, -1)) * scale
        keep = local.expand(B, self.h, T, T)
        if T > self.window and self.topk > 0:  # type: ignore[operator]
            far = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-self.window)  # type: ignore[operator]
            s_far = ((q.float() @ k.float().transpose(-2, -1)) * scale).masked_fill(~far, float("-inf"))
            vals, idx = s_far.topk(min(self.topk, T), dim=-1)
            sel = torch.zeros_like(keep).scatter(-1, idx, torch.isfinite(vals))
            scores = torch.where(local, scores, s_far)
            keep = keep | sel
        attn = scores.masked_fill(~keep, float("-inf")).softmax(-1)
        out = attn.to(v.dtype) @ v
        return self.proj(out.transpose(1, 2).reshape(B, T, D))


class GatedLinearRNN(nn.Module):
    """h_t = (1 - z_t) h_{t-1} + z_t g(v_t), z_t = sigmoid(W_z x_t): diagonal, input-gated.

    Computed in log space with a parallel scan (cumsum + logcumsumexp), as in minGRU
    (Feng et al., 2024). Gate biases are spread over [-7, 0] so channels start with
    retention time-scales from ~1 to ~1000 steps.
    """

    def __init__(self, d: int, expand: float = 4 / 3):
        super().__init__()
        e = max(8, int(round(d * expand / 8)) * 8)
        self.in_proj = nn.Linear(d, 2 * e)
        self.out_proj = nn.Linear(e, d, bias=False)
        with torch.no_grad():
            self.in_proj.bias[:e].uniform_(-7.0, 0.0)
            self.in_proj.bias[e:].zero_()

    def forward(self, x: Tensor, pos: Tensor | None = None, mask: Tensor | None = None) -> Tensor:
        k, v = self.in_proj(x).float().chunk(2, dim=-1)
        log_coeff = -F.softplus(k)  # log(1 - z)
        log_g = torch.where(v >= 0, torch.log(F.relu(v) + 0.5), -F.softplus(-v))
        log_values = -F.softplus(-k) + log_g  # log z + log g(v)
        a_star = torch.cumsum(log_coeff, dim=1)
        log_h = a_star + torch.logcumsumexp(log_values - a_star, dim=1)
        return self.out_proj(torch.exp(log_h).to(x.dtype))


class FFN(nn.Module):
    def __init__(self, d: int, mult: int = 4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, mult * d), nn.GELU(), nn.Linear(mult * d, d))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Block(nn.Module):
    def __init__(self, d: int, mixer: nn.Module, ffn_mult: int = 4):
        super().__init__()
        self.norm1, self.mixer, self.norm2, self.ffn = RMSNorm(d), mixer, RMSNorm(d), FFN(d, ffn_mult)

    def forward(self, x: Tensor, pos: Tensor | None = None, mask: Tensor | None = None) -> Tensor:
        x = x + self.mixer(self.norm1(x), pos=pos, mask=mask)
        return x + self.ffn(self.norm2(x))


class LayerStack(nn.Module):
    """A stack of blocks, each with its own causal mixer, applied to the whole sequence."""

    def __init__(self, cfg: MemoryConfig, mixers: list[nn.Module]):
        super().__init__()
        self.blocks = nn.ModuleList(Block(cfg.d_model, m, cfg.ffn_mult) for m in mixers)

    def forward(self, x: Tensor) -> Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


class RecurrentMemoryTransformer(nn.Module):
    """RMT-style: each chunk is [read memory | frames | write memory]; write outputs carry over.

    Frames attend causally within their chunk and to the read memory; write tokens attend to
    everything in the chunk. Gradients flow through the memory across all chunks (BPTT).
    """

    def __init__(self, cfg: MemoryConfig):
        super().__init__()
        d, self.M, self.chunk = cfg.d_model, cfg.mem_tokens, cfg.local_window
        self.blocks = nn.ModuleList(Block(d, Attention(d, cfg.n_heads), cfg.ffn_mult) for _ in range(cfg.n_layers))
        self.mem_init = nn.Parameter(torch.randn(self.M, d) * 0.02)
        self.write_emb = nn.Parameter(torch.randn(self.M, d) * 0.02)
        self.mem_norm = RMSNorm(d)

    def _layout(self, n: int, device: torch.device) -> tuple[Tensor, Tensor]:
        M, S = self.M, 2 * self.M + n
        mask = torch.zeros(S, S, dtype=torch.bool, device=device)
        mask[:M, :M] = True
        mask[M : M + n, :M] = True
        mask[M : M + n, M : M + n] = torch.tril(torch.ones(n, n, dtype=torch.bool, device=device))
        mask[M + n :, :] = True
        pos = torch.cat(
            [
                torch.zeros(M, device=device),
                torch.arange(1, n + 1, device=device),
                torch.full((M,), n + 1, device=device),
            ]
        )
        return mask, pos

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        mem = self.mem_init.to(x.dtype).unsqueeze(0).expand(B, -1, -1)
        write = self.write_emb.to(x.dtype).unsqueeze(0).expand(B, -1, -1)
        outs = []
        for s in range(0, T, self.chunk):
            xc = x[:, s : s + self.chunk]
            n = xc.shape[1]
            mask, pos = self._layout(n, x.device)
            h = torch.cat([mem.to(x.dtype), xc, write], dim=1)
            for blk in self.blocks:
                h = blk(h, pos=pos, mask=mask)
            outs.append(h[:, self.M : self.M + n])
            mem = self.mem_norm(h[:, self.M + n :])
        return torch.cat(outs, dim=1)


MemoryFactory = Callable[[MemoryConfig], nn.Module]
MEMORY_REGISTRY: dict[str, MemoryFactory] = {}


def register_memory(name: str) -> Callable[[MemoryFactory], MemoryFactory]:
    def deco(fn: MemoryFactory) -> MemoryFactory:
        MEMORY_REGISTRY[name] = fn
        return fn

    return deco


@register_memory("attn")
def _attn(cfg: MemoryConfig) -> nn.Module:
    return LayerStack(cfg, [Attention(cfg.d_model, cfg.n_heads, cfg.context) for _ in range(cfg.n_layers)])


@register_memory("retrieval")
def _retrieval(cfg: MemoryConfig) -> nn.Module:
    d, h, w = cfg.d_model, cfg.n_heads, cfg.local_window
    return LayerStack(
        cfg, [RetrievalAttention(d, h, w, cfg.topk) if i % 2 else Attention(d, h, w) for i in range(cfg.n_layers)]
    )


@register_memory("ssm")
def _ssm(cfg: MemoryConfig) -> nn.Module:
    return LayerStack(cfg, [GatedLinearRNN(cfg.d_model, cfg.ssm_expand) for _ in range(cfg.n_layers)])


@register_memory("hybrid")
def _hybrid(cfg: MemoryConfig) -> nn.Module:
    d, h, w = cfg.d_model, cfg.n_heads, cfg.local_window
    return LayerStack(
        cfg, [Attention(d, h, w) if i % 2 else GatedLinearRNN(d, cfg.ssm_expand) for i in range(cfg.n_layers)]
    )


@register_memory("memtok")
def _memtok(cfg: MemoryConfig) -> nn.Module:
    return RecurrentMemoryTransformer(cfg)


def build_memory(cfg: MemoryConfig) -> nn.Module:
    return MEMORY_REGISTRY[cfg.kind](cfg)
