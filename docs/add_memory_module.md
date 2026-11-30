# Add your own memory module in 50 lines

Every model in Out of Sight (world model and policy) calls one **memory backbone**:
a causal module mapping a sequence of frame tokens `(B, T, D)` to `(B, T, D)`.
You add a mechanism by registering a factory; the training, evaluation, cost
benchmark, figures and tables all pick it up by name.

## 1. Write a causal mixer

A *mixer* is one layer's time-mixing operation. It receives the normalised
residual stream and must be **causal**: output `t` may depend only on inputs `<= t`.
`LayerStack` wraps each mixer with RMSNorm, a residual connection and an FFN, exactly
like the built-in variants. To keep comparisons fair, aim for ~4·d² parameters per
mixer (the size of an attention layer).

[`examples/linear_attention.py`](../examples/linear_attention.py) is a complete example
(causal linear attention, ~30 lines):

```python
@register_memory("linattn")
def build_linear_attention(cfg: MemoryConfig) -> nn.Module:
    return LayerStack(cfg, [CausalLinearAttention(cfg.d_model, cfg.n_heads) for _ in range(cfg.n_layers)])
```

Mixers take `forward(x, pos=None, mask=None)`. Ignore `pos` and `mask` unless you need
them. If your mechanism is not a per-layer mixer (for example, a recurrence over chunks
like `memtok`), register any `nn.Module` with the same `(B, T, D) -> (B, T, D)`
contract. See `RecurrentMemoryTransformer` in `src/outofsight/models/memory.py`.

## 2. Check causality

```python
from outofsight.models import build_memory, parse_variant
net = build_memory(parse_variant("linattn", d_model=32, n_layers=2, n_heads=2))
```

Perturb the input at step `t`, then check that outputs before `t` do not change.
`tests/test_plugin.py` runs this check on the example.

## 3. Train and evaluate it

```bash
oos --plugin examples/linear_attention.py --config pilot train --variant linattn
oos --plugin examples/linear_attention.py --config pilot eval --what permanence --variant linattn
oos --plugin examples/linear_attention.py --config pilot eval --what cost --variants attn64,ssm,linattn
oos --config pilot figures
```

To add it to a whole grid, list it under `variants:` in a config file and run
`oos --plugin examples/linear_attention.py --config my.yaml suite`.

## Rules that keep results comparable

- Do not change the tokenizer, probe, data or evaluation code. Those are the benchmark.
- Report the parameter count. `results/runs/<job>/done.json` stores it automatically.
- Use the same seeds and step budget as the config you compare against.
