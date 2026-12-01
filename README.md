# Out of Sight

**A controlled study of memory for object permanence and in-context learning in small video world models and policies.**

[![ci](https://github.com/KvnFltr/out-of-sight/actions/workflows/ci.yml/badge.svg)](https://github.com/KvnFltr/out-of-sight/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An object leaves the frame. *k* frames later the camera turns back. Does the model
remember what was there?

<!-- HERO -->
![The same object leaves and comes back; each column is a different memory mechanism](results/pilot_cpu/figures/hero.gif)

*CPU pilot (1 seed, small models). Left: ground truth. Other columns: the one-step
prediction of world models that differ **only** in their memory mechanism. The red box
marks the target when it comes back.*
<!-- /HERO -->

Out of Sight is a small benchmark you can rerun on a laptop for the pilot, or on free
Kaggle GPUs for the main runs. It isolates three questions:

- **RQ1, object permanence.** When an object is out of view for *k* frames, which memory
  mechanism lets a small action-conditioned video world model bring it back correctly?
  How does this scale with *k* and with compute?
- **RQ2, in-context learning.** Can a policy get better at a new task using only its
  earlier episodes in context, with no weight updates? Which memory helps most?
- **RQ3, cost.** What do accuracy, GPU memory and speed look like as the context grows?

## 30-second quickstart

```bash
pip install "outofsight[torch] @ git+https://github.com/KvnFltr/out-of-sight"
oos --config tiny all          # the whole pipeline end to end in about a minute on CPU
```

Use only the environment (numpy + gymnasium, no torch):

```python
import gymnasium as gym
import outofsight.env  # registers OutOfSight2D-v0 and OutOfSight-DarkRoom-v0

env = gym.make("OutOfSight2D-v0", size=32, density=0.08)
obs, info = env.reset(seed=0)            # obs: 64x64x3 uint8 egocentric view
obs, _, _, _, info = env.step(4)         # move right; info["visible_objects"] is the ground truth
```

## What is compared

All models share one tokenizer, one probe, one training recipe and the same parameter
budget per layer. Only the **memory backbone** changes:

| variant | mechanism |
|---|---|
| no memory (`attn1`) | sees the current token only, i.e. frames t and t-1 (control) |
| attention-16 / 64 / 256 | causal sliding-window attention |
| memory tokens (`memtok`) | 16-frame chunks plus 8 recurrent memory tokens (RMT-style) |
| retrieval | 16-frame local attention plus exact top-8 retrieval of past frames |
| SSM (`ssm`) | diagonal input-gated linear recurrence, plain-PyTorch parallel scan |
| hybrid | alternating SSM and 16-frame local attention layers |

How the benchmark works: the floor colour encodes position, so *where am I* is always
visible. Only *what was here* needs memory. Revisit episodes hide a target for exactly
*k* frames, then step back onto the last position from which it was seen. A frozen
probe, trained only on real frames, checks whether the predicted frame shows the right
object (identity) in the right cell (position). Full protocol:
[docs/index.md](docs/index.md).

## Results

**CPU pilot** (1 seed, 2-layer models) below. The pre-registered main runs (3 seeds, 6-layer
models, 2x T4) replace this block when they finish.

<!-- RESULTS -->
*Config `pilot`: 1 seed(s), d=256, 2 layers, 64-frame training episodes. Shaded bands and brackets: 95% bootstrap CIs.*

![Reappearance accuracy vs gap](results/pilot_cpu/figures/permanence_vs_gap.png)

Reappearance accuracy (probe reads the right identity in the right cell), by gap *k*:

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

![In-context return per episode](results/pilot_cpu/figures/incontext_return.png)

| policy | return, episode 1 | return, last episode | last - first [95% CI] |
|---|---|---|---|
| attention-16 | 0.95 | 4.58 | +3.62 [+1.95, +5.28] |
| SSM | 0.97 | 12.52 | +11.55 [+9.89, +13.09] |
| oracle (shortest path) | | 16.62 | |

![Compute cost vs context length](results/pilot_cpu/figures/cost_cpu.png)
<!-- /RESULTS -->

## Pre-registration (frozen before the main runs)

This section was committed and tagged `v0.2.0-prereg` **before** any main-configuration
run. The tag and its commit date are the public record. The main runs use exactly that
code and `src/outofsight/configs/main.yaml`. The CPU pilot was used only to check the
pipeline and to choose the main configuration.

**Why 50k training worlds.** In the CPU pilot, a world model trained on 600 worlds (each
seen 80 times) recalled the hidden object in 100% of *training* revisits and 1% of
held-out ones. Trained on 20,000 worlds, it scored 33% on both. It had memorised the small
set of worlds in its weights instead of using its context
(`results/fast/diagnostics/memorization.json`, reproduce with `oos --config fast diagnose`).
The main runs therefore draw from 50k procedurally generated worlds, so each world is seen
about 4 times.

**Design.** 8 world-model variants (no memory; attention-16, -64, -256; memory tokens;
retrieval; SSM; hybrid), 3 training seeds each, 6000 steps. Gap suite *k* ∈ {8, 16, 32,
64, 128, 256, 512} with 128 test episodes per gap; training episodes are 256 frames
long (30% single revisits, 50% chained revisits, 20% random walks), so *k* = 512 tests
generalisation beyond the training length. Density suite at
*k* = 64 with object density {0.04, 0.08, 0.16}. The same 8 variants as Algorithm
Distillation policies, 3 seeds each, evaluated on 16 held-out goals x 8 repeats for 16
consecutive episodes. Ablations, one seed each, for attention-256, SSM and hybrid: model
size (3 or 6 layers at d = 256, 8 layers at d = 384) and data size (5k vs 50k
procedurally generated training worlds). Jobs run in priority order (main grid by seed,
then ablations). A job not started 10.5 h into the Kaggle session is reported as not run.

**Primary metric.** Reappearance accuracy: whether the frozen probe gives the target's
identity at the target's cell in the predicted frame *t_r*.

**Pre-registered comparisons.** Each is a paired difference with a 95% hierarchical
bootstrap CI (2000 resamples; seeds, then shared episodes). A difference is called
reliable if its CI excludes 0. We report every comparison and apply no
multiple-comparison correction, so read them as estimates with uncertainty.

1. *Long memory vs none.* For each of memory tokens, retrieval, SSM and hybrid against
   no memory, at every *k* > 32.
2. *Window limits (sanity check).* For each attention window *W* against no memory, at
   every *k* > 2*W*. We expect the difference to fall to ≈ 0 once *k* exceeds the
   receptive field L·(W−1)+1 (frames t and t−1 are stacked in each token).
3. *Interference.* Accuracy at density 0.16 vs 0.04 (*k* = 64), per variant.
4. *In-context learning.* Last-episode minus first-episode return on held-out goals,
   per variant.
5. *Cost.* Training tokens/s and peak memory at T ∈ {64, …, 2048}; descriptive only, no
   test.

**Predictions** (directional; recorded so they can be checked, not assumed):
(P1) attention-W falls to the no-memory level beyond its receptive field;
(P2) at least one fixed-size memory (SSM, hybrid or memory tokens) stays reliably above
no memory at *k* = 256;
(P3) retrieval is the most accurate long-memory variant at *k* ≤ 256, but loses more
accuracy than SSM as density rises;
(P4) at *k* = 512, beyond the training length, every variant loses accuracy relative to
*k* = 256;
(P5) policies whose context covers several episodes (attention-256 and the long-memory
variants) improve across episodes; attention-16 and no memory do not.

**No exclusions.** Every run is reported. A run that diverges is reported as a failure
and is not rerun with a new seed.

## Reproduce

| step | where | time |
|---|---|---|
| CPU pilot | `oos --config pilot all` | about 1 to 2 h on a 16-core CPU |
| main runs | [`notebooks/kaggle_main.ipynb`](notebooks/kaggle_main.ipynb) on Kaggle (GPU T4 x2) | see the notebook output |
| figures, tables, LaTeX macros | `oos --config main figures` | seconds |

Each run writes `results/<config>/`: per-run logs (`runs/`), per-episode evaluation
records (`permanence/`, `incontext/`), cost measurements (`cost/`), figures, `table.md`,
`summary.json` and `macros.tex`. The paper reads every number from `macros.tex`.

## Add your own memory mechanism

Register a causal `(B, T, D) -> (B, T, D)` module and every experiment, figure and table
picks it up: [docs/add_memory_module.md](docs/add_memory_module.md). The worked example
adds linear attention in about 30 lines.

## Limitations

- The worlds are 2D grids with static objects and an observable position. This isolates
  memory on purpose but leaves out 3D perception, moving objects and path integration.
- Revisits return to the exact viewpoint of the last sighting, so recall is keyed by
  position. Recalling an object from a *new* viewpoint is harder: in our pilot no model
  managed it at this scale. It is not measured here.
- Models are small (≈1 to 15M parameters) and trained briefly, so the conclusions are
  about mechanisms at this scale. They are not claims about large video models.
- The tokenizer and probe are frozen and shared. A probe miss can come from the
  tokenizer, which the oracle row bounds.
- Retrieval is exact top-k over all past frames, so its compute is O(T²). An approximate
  index would change its cost, not its accuracy.
- The in-context learning source is a hand-designed explorer, not an RL learner, which
  keeps histories short enough for free GPUs.

## Citation

See [CITATION.cff](CITATION.cff).

## Licence

MIT
