---
license: mit
library_name: pytorch
tags: [world-models, memory, object-permanence, in-context-learning, state-space-models, benchmark]
datasets: [KvnFltr/out-of-sight-data]
---

# Out of Sight: checkpoints

World models and in-context policies from **Out of Sight**, a controlled benchmark of memory for
object permanence and in-context learning ([code](https://github.com/KvnFltr/out-of-sight)). Configuration `pilot`:
d=256, 2 layers, seeds [0].

Every checkpoint is a `torch.save` dict with `state_dict` and `meta` (variant, seed, parameter
count, training time, full config). Load it with the package:

```python
from outofsight.config import load_config
from outofsight.train.common import load_ckpt
from outofsight.train.pipelines import build_world_model

cfg = load_config("pilot")
model = build_world_model(cfg, "ssm")
meta = load_ckpt("world-ssm-main-s0.pt", model)
```

`tokenizer.pt`, `probe.pt` and `latent_table.npy` are the frozen tokenizer, the frozen probe and
the exact per-cell latent lookup table that every model uses.

## Reappearance accuracy (identity and position of the returning object), by gap k

| variant | params | k=4 | k=8 | k=16 | k=32 | k=48 | k=96 |
|---|---|---|---|---|---|---|---|
| no memory | 2.0M | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| attention-16 | 2.0M | 0.67 [0.55, 0.80] | 0.69 [0.58, 0.80] | 0.02 [0.00, 0.05] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.02 [0.00, 0.05] |
| attention-64 | 2.0M | 0.66 [0.53, 0.78] | 0.66 [0.55, 0.77] | 0.50 [0.38, 0.62] | 0.47 [0.34, 0.59] | 0.25 [0.16, 0.36] | 0.00 [0.00, 0.00] |
| memory tokens | 2.0M | 0.39 [0.27, 0.52] | 0.25 [0.14, 0.36] | 0.06 [0.02, 0.12] | 0.02 [0.00, 0.05] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| retrieval | 2.0M | 0.59 [0.47, 0.70] | 0.64 [0.52, 0.77] | 0.34 [0.23, 0.47] | 0.17 [0.09, 0.27] | 0.22 [0.12, 0.33] | 0.08 [0.02, 0.14] |
| SSM | 2.0M | 0.12 [0.05, 0.20] | 0.03 [0.00, 0.08] | 0.02 [0.00, 0.05] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| hybrid | 2.0M | 0.75 [0.64, 0.86] | 0.69 [0.58, 0.80] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.02 [0.00, 0.05] |
| oracle | - | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |

95% hierarchical bootstrap confidence intervals over seeds and test episodes.

## Runs included

`policy-attn16-main-s0`, `policy-ssm-main-s0`, `world-attn1-main-s0`, `world-attn16-main-s0`, `world-attn64-main-s0`, `world-hybrid-main-s0`, `world-memtok-main-s0`, `world-retrieval-main-s0`, `world-ssm-main-s0`

## Intended use and limitations

These checkpoints are research artefacts for studying memory mechanisms at small scale (2D
procedural worlds, 2 to 15M parameters). They are not general-purpose video models.
