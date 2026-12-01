# Out of Sight: interview prep sheet

Numbers marked *(pilot)* come from `results/pilot_cpu/`. Main-run numbers go in after the
pre-registered Kaggle run finishes.

## Design choices: why, main alternative, why not

| choice | why | main alternative | why not |
|---|---|---|---|
| 2D grid world, position visible through the floor colour | isolates *what was here* from *where am I* | 3D or Minecraft-like worlds | perception and path integration would confound memory; too slow for free GPUs |
| return through the exit cell onto the last viewpoint | turns permanence into "recognise the place, recall its surroundings", which small models can learn | return from any viewpoint | needs path integration; every mechanism scored 0 in the pilot, so it could not tell them apart |
| cell-aligned patch tokenizer (stride-8 conv + 1x1 convs) | one latent per world cell, so the probe is exact and encoding becomes a table lookup | conv AE with overlapping strides, or a VQ-VAE | overlapping strides smeared 8-px shapes across cells, so the probe could no longer read real frames reliably |
| frozen per-cell probe trained on real frames only | scores identity and position of the *generated* frame without trusting pixels | pixel MSE only | MSE rewards blurry "average" frames; it can't say whether the object is there |
| one token per frame, frames t and t-1 stacked | keeps sequences short (T tokens), so attention-256 and long gaps fit on a T4 | spatial tokens (64 per frame) | 64x longer sequences; out of budget for 57 runs |
| 50k procedural training worlds | each world seen ~4 times, so the model must use its context | a few hundred fixed worlds | the model memorised them: 100% recall on training worlds, 1% on new ones; with 20k worlds, 33% on both *(pilot diagnostic)* |
| matched mixer size (~4 d^2 per layer) | differences come from the mechanism, not the parameter count | free-form models | confounds capacity with mechanism |
| gated linear recurrence (minGRU family), plain PyTorch | runs anywhere (CPU, T4), parallel scan, input-dependent gates | Mamba with CUDA kernels | custom kernels break the "free GPU, CPU pilot" constraint |
| retrieval = exact top-k over all past keys, content-only scores | the cleanest form of the mechanism; no extrapolation in position | approximate kNN index | changes cost, not accuracy; harder to reason about |
| Algorithm Distillation on a hand-designed explorer | histories show learning within ~5 episodes, so short contexts suffice | distilling a real RL learner | needs hundreds of episodes per history: contexts too long for the budget |
| hierarchical bootstrap (seeds, then episodes), paired by episode | 3 seeds is small, so resample both levels honestly | t-test over seeds | ignores the episode-level variance and the pairing |
| pre-registration (git tag) + numbers only through LaTeX macros | no garden of forking paths, no hand-typed numbers | analyse after seeing results | the easiest way to fool yourself |

## The 10 most likely questions

1. **Why do SSMs scale linearly with context, and what is the catch?** The state is fixed-size:
   each step updates `h_t = a_t * h_{t-1} + b_t`, so compute and memory grow with T, not T^2.
   The catch is that everything from the past must be squeezed into that state. Recall of an
   arbitrary earlier item is limited by state size (Jelassi et al. 2024). Our pilot SSM recalled
   12% at k=4 versus 66% for attention *(pilot)*.
2. **When does retrieval fail with distractors?** When the query matches many past frames: lookalike
   places or objects compete for the top-k slots. More distractors dilute the match, so accuracy
   drops with density (retrieval: 33% at density 0.04, 9% at 0.16, k=32 *(pilot)*). It also fails
   when the useful information is spread over many frames, more than k.
3. **In-context learning vs fine-tuning?** In-context learning adapts through the activations within
   one forward pass over the history, with no gradient step. Fine-tuning changes the weights. ICL
   is fast and leaves the model unchanged, but it is bounded by context and memory. Our policies
   improve on unseen goals with frozen weights.
4. **How did you avoid leakage between train and test worlds?** Every episode is seeded by (split,
   index), so splits never share a world. The pilot then showed a subtler leak: with few training
   worlds, the model memorised them. We fixed it with a 50k-world pool and always report held-out recall.
5. **Why not just use full attention with a long window?** Cost is quadratic in T, and it does not
   extrapolate: attention-64 fell to 0% at k=96 *(pilot)*. Its memory ends at its window.
6. **Why does attention-16 still recall at k=8 but not k=16?** Stacked windows reach L*(W-1)+1
   frames back. The answer is the frame k+1 steps earlier, which must also be inside what the
   retrieval head can see.
7. **What does the oracle tell you?** The probe on the true frame's latent scores 100%. So a miss is
   the world model's fault, not the tokenizer's or the probe's.
8. **How do you know the probe is not fooled by blurry predictions?** It was trained only on real
   latents and takes the arg-max class at one cell. A blurry blend falls into "empty" or a wrong
   class, which counts as an error. Pixel error on the cell is reported as a second metric.
9. **What would you do with 100x compute?** Recall from new viewpoints (path integration), spatial
   tokens, 3D worlds, and a sweep of SSM state size against recall.
10. **What did you learn that surprised you?** Null results were mostly about learnability: a lossy
    frame token, too sparse a signal, and memorisation. A null result needs controls (oracle, a
    decoder handed the answer, held-out worlds) before it can mean "no memory".

## Reading list (6 papers)

1. Laskin et al., *In-context Reinforcement Learning with Algorithm Distillation*, ICLR 2023.
2. Jelassi et al., *Repeat After Me: Transformers are Better than State Space Models at Copying*, ICML 2024.
3. Po et al., *Long-Context State-Space Video World Models*, ICCV 2025.
4. Xiao et al., *WorldMem: Long-term Consistent World Simulation with Memory*, NeurIPS 2025.
5. Bulatov et al., *Recurrent Memory Transformer*, NeurIPS 2022 (with Wu et al., *Memorizing Transformers*, ICLR 2022).
6. Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023 (with Feng et al., *Were RNNs All We Needed?*, 2024).
