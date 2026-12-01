"""Hugging Face release: model and dataset cards built from results/, plus upload (``oos hub``).

Authentication uses the local ``huggingface-cli login`` cache; no token is read or written here.
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import ExperimentCfg
from .train.common import Paths

GITHUB = "https://github.com/KvnFltr/out-of-sight"


def _table(paths: Paths) -> str:
    f = paths.results / "table.md"
    return f.read_text(encoding="utf-8").strip() if f.exists() else "_Results table not generated yet._"


def model_card(cfg: ExperimentCfg, paths: Paths, dataset_repo: str) -> str:
    runs = sorted(p.parent.name for p in (paths.results / "runs").glob("*/done.json"))
    return f"""---
license: mit
library_name: pytorch
tags: [world-models, memory, object-permanence, in-context-learning, state-space-models, benchmark]
datasets: [{dataset_repo}]
---

# Out of Sight: checkpoints

World models and in-context policies from **Out of Sight**, a controlled benchmark of memory for
object permanence and in-context learning ([code]({GITHUB})). Configuration `{cfg.name}`:
d={cfg.model.d_model}, {cfg.model.n_layers} layers, seeds {cfg.seeds}.

Every checkpoint is a `torch.save` dict with `state_dict` and `meta` (variant, seed, parameter
count, training time, full config). Load it with the package:

```python
from outofsight.config import load_config
from outofsight.train.common import load_ckpt
from outofsight.train.pipelines import build_world_model

cfg = load_config("{cfg.name}")
model = build_world_model(cfg, "ssm")
meta = load_ckpt("world-ssm-main-s0.pt", model)
```

`tokenizer.pt`, `probe.pt` and `latent_table.npy` are the frozen tokenizer, the frozen probe and
the exact per-cell latent lookup table that every model uses.

## Reappearance accuracy (identity and position of the returning object), by gap k

{_table(paths)}

95% hierarchical bootstrap confidence intervals over seeds and test episodes.

## Runs included

{", ".join(f"`{r}`" for r in runs) or "_none yet_"}

## Intended use and limitations

These checkpoints are research artefacts for studying memory mechanisms at small scale (2D
procedural worlds, 2 to 15M parameters). They are not general-purpose video models.
"""


def dataset_card(cfg: ExperimentCfg, paths: Paths) -> str:
    d, e = cfg.data, cfg.eval
    size = f"{d.world_size}x{d.world_size}"
    return f"""---
license: mit
tags: [world-models, memory, object-permanence, reinforcement-learning, procedural]
---

# Out of Sight: data

Compact episode files for **Out of Sight** ([code]({GITHUB})). They store worlds (object
positions and identities) and agent trajectories, not pixels. Frames are re-rendered exactly with
`outofsight.data.EpisodeStore(path).frames(i)`, or encoded with the per-cell lookup table. Every
file can also be regenerated bit for bit with `oos --config {cfg.name} data`.

| file | content |
|---|---|
| `train.npz` | {d.n_train:,} training episodes ({d.episode_len + 1} frames, {size} worlds, density {d.density}) |
| `val.npz` | {d.n_val} validation episodes |
| `test_gaps.npz` | revisit episodes, {e.n_episodes} per gap k in {e.gaps} |
| `test_density.npz` | revisit episodes at k={e.density_gap}, {e.n_episodes} per density in {e.densities} |
| `darkroom.npz` | Algorithm Distillation learning histories (train goals) and the held-out test goals |

Splits use disjoint seed streams (split code, index), so no test world appears in training.
"""


def write_cards(cfg: ExperimentCfg, paths: Paths, dataset_repo: str) -> tuple[Path, Path]:
    out = paths.results / "hub"
    out.mkdir(parents=True, exist_ok=True)
    (out / "README_model.md").write_text(model_card(cfg, paths, dataset_repo), encoding="utf-8")
    (out / "README_dataset.md").write_text(dataset_card(cfg, paths), encoding="utf-8")
    return out / "README_model.md", out / "README_dataset.md"


def upload(cfg: ExperimentCfg, paths: Paths, model_repo: str, dataset_repo: str) -> dict[str, str]:
    from huggingface_hub import HfApi

    api = HfApi()
    model_readme, data_readme = write_cards(cfg, paths, dataset_repo)
    api.create_repo(model_repo, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(paths.ckpt), repo_id=model_repo, repo_type="model")
    api.upload_file(path_or_fileobj=str(model_readme), path_in_repo="README.md", repo_id=model_repo)
    api.create_repo(dataset_repo, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=str(paths.data), repo_id=dataset_repo, repo_type="dataset")
    api.upload_file(
        path_or_fileobj=str(data_readme), path_in_repo="README.md", repo_id=dataset_repo, repo_type="dataset"
    )
    urls = {
        "model": f"https://huggingface.co/{model_repo}",
        "dataset": f"https://huggingface.co/datasets/{dataset_repo}",
    }
    print(json.dumps(urls, indent=1))
    return urls
