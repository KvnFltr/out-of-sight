---
license: mit
tags: [world-models, memory, object-permanence, reinforcement-learning, procedural]
---

# Out of Sight: data

Compact episode files for **Out of Sight** ([code](https://github.com/KvnFltr/out-of-sight)). They store worlds (object
positions and identities) and agent trajectories, not pixels. Frames are re-rendered exactly with
`outofsight.data.EpisodeStore(path).frames(i)`, or encoded with the per-cell lookup table. Every
file can also be regenerated bit for bit with `oos --config pilot data`.

| file | content |
|---|---|
| `train.npz` | 20,000 training episodes (65 frames, 24x24 worlds, density 0.08) |
| `val.npz` | 32 validation episodes |
| `test_gaps.npz` | revisit episodes, 64 per gap k in [4, 8, 16, 32, 48, 96] |
| `test_density.npz` | revisit episodes at k=32, 64 per density in [0.04, 0.08, 0.16] |
| `darkroom.npz` | Algorithm Distillation learning histories (train goals) and the held-out test goals |

Splits use disjoint seed streams (split code, index), so no test world appears in training.
