# Out of Sight: documentation

Out of Sight is a small, fully controlled benchmark for one question: **when something
leaves the field of view, which memory mechanism lets a small model bring it back
correctly?** It also covers the same question for in-context reinforcement learning.

- [Benchmark protocol](#benchmark-protocol)
- [Models](#models)
- [Metrics and statistics](#metrics-and-statistics)
- [Command line](#command-line)
- [Add your own memory module](add_memory_module.md)

## Benchmark protocol

### OutOfSight-2D (object permanence)

| property | value |
|---|---|
| world | `size x size` grid (32 in the main runs), static objects at ~8% of cells |
| object identity | 4 shapes x 6 colours = 24 identities |
| observation | 64x64 RGB egocentric view of 8x8 cells (8 px per cell); the agent sits at cell (4, 4) |
| actions | noop, up, down, left, right (one cell per step) |
| floor | colour is a smooth function of world position, so position can be read from any frame |
| ground truth | `info["agent"]`, `info["visible_objects"]` (view cell, identity) |

The floor makes *where am I* observable. Only *what was here* needs memory. This keeps
the benchmark focused on memory instead of path integration.

**Revisit episodes.** A target object starts in view for `burn_in` steps. The agent
walks out of view and wanders for exactly `k` frames with the target out of view. The
wander is a momentum random walk constrained by a BFS distance field so that it stays
out of view and can still get back in time. At frame `t_r` the agent steps back onto
**the last position from which it saw the target**. Because the world is static, frame
`t_r` equals the frame seen `k + 1` steps earlier. Recall is keyed by position, which
the floor colour makes observable, so the test needs no path integration. Every move
is effective (never blocked by a wall), so actions fully determine the view shift.
While the target is out of view, the agent sees other objects, which act as
distractors.

*Why exact revisits.* In an earlier version, the agent came back to *any* position from
which the target was visible. Recall then needed the displacement since the last
sighting. In the CPU pilot (5M-parameter frame-token models) every mechanism, including
full attention, stayed at 0% even at `k = 4`, so that version could not tell the
mechanisms apart. Recall from a new viewpoint is left for future work.

**Splits.** Every episode is generated from the seed `(split code, index)`. Training,
validation, the gap suite and the density suite use disjoint seed streams, so no test
world appears in training. The training set mixes revisit episodes (gap drawn
log-uniformly up to the episode length) with free random walks.

### Dark-Room (in-context RL)

A 9x9 room. The agent starts in the centre and observes only its own cell. A hidden goal
gives reward 1 at every step the agent stands on it. Episodes last 20 steps. The 80
possible goals are split into 64 training goals and 16 held-out test goals.

The policy is trained by *Algorithm Distillation* on learning histories of a source
algorithm, the **Explorer**. Within one history the Explorer sweeps unvisited cells
until it finds the goal, then exploits it with noise that decays from one episode to
the next. At test time the policy plays 16 consecutive episodes on a held-out goal with
no weight updates. Any improvement across those episodes comes from its context.

## Models

| component | design |
|---|---|
| tokenizer | cell-aligned patch autoencoder (stride-8 conv + 1x1 convs), 64x64x3 to 8x8xC (C = 8); latent cell (i, j) encodes exactly world cell (i, j); frozen |
| probe | per-cell MLP on latents to 25 classes (empty + 24 identities); trained on real-frame latents only; frozen |
| world model | one token per frame (linear(frame t) + linear(frame t-1) + action embedding; two stacked frames as in DQN) through the memory backbone, the only path for older information. A FiLM-conditioned 3x3 conv head predicts the next latent from the current frame's cells plus a spatial read-out of the backbone state. MSE, with newly revealed cells up-weighted (x4) |
| policy | embeddings of (cell, x, y, previous action, previous reward, step-in-episode), then memory backbone, then action logits; cross-entropy on the source algorithm's actions |

Memory backbones (same depth, same width, ~4d² parameters per mixer):

| name | mechanism | memory reach |
|---|---|---|
| `attn1` | attention over the current token only (frames t and t-1): the **no-memory control** | 1 frame |
| `attn16/64/256` | causal sliding-window attention with RoPE | L·(W−1)+1 frames through stacked windows |
| `memtok` | 16-frame chunks with 8 read/write memory tokens carried across chunks (RMT) | unbounded, fixed size |
| `retrieval` | 16-frame local attention, plus top-8 retrieval over all earlier frames in every other layer | unbounded, grows with T |
| `ssm` | diagonal input-gated linear recurrence (minGRU/HGRN family), log-space parallel scan | unbounded, fixed size |
| `hybrid` | alternating `ssm` and 16-frame local attention layers | unbounded, fixed size |

## Metrics and statistics

- **Reappearance accuracy.** The model gets the true frames up to `t_r − 1` and
  predicts frame `t_r`. The frozen probe reads the predicted latent at the target's
  view cell. The prediction is correct when the probe returns the target's identity
  at that cell, so it checks identity and position together. The **oracle** row
  applies the same probe to the true frame's latent; it bounds what the tokenizer and
  probe allow.
- **Pixel error.** MSE between the decoded prediction and the true frame on the
  target's 8x8 cell.
- **Interference.** Reappearance accuracy at a fixed gap while the object density
  (the number of distractors seen during the gap) varies.
- **In-context return.** Return in each of the 16 consecutive episodes on held-out
  goals, compared with the source algorithm and the oracle (shortest path).
- **Cost.** Training and inference tokens/s, plus peak GPU memory, against context
  length.
- **Statistics.** 3 training seeds x 128 evaluation episodes. Confidence intervals
  are 95% hierarchical bootstrap: seeds are resampled, then episodes. Comparisons use
  a paired bootstrap, because every variant sees the same evaluation episodes.

## Command line

```bash
oos --config pilot data                                   # worlds, eval suites, Dark-Room histories
oos --config pilot train --what tokenizer                 # tokenizer + probe + latent cache
oos --config pilot train --memory ssm --seed 0            # one world model
oos --config pilot eval --what permanence --memory ssm    # its permanence evaluation
oos --config pilot train --what policy --memory hybrid    # one in-context policy
oos --config pilot suite --queue 0/2                      # half of the full grid (cached)
oos --config pilot figures                                # figures, tables, macros, GIF
accelerate launch -m outofsight.cli.main --config main train --memory hybrid   # multi-GPU DDP
```

Every option can be overridden from the command line, for example
`--set world.steps=500 --set model.d_model=192`.
