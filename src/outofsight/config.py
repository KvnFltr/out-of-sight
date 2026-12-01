"""Typed experiment configuration loaded from YAML (packaged presets: tiny, pilot, main)."""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataCfg:
    world_size: int = 32
    density: float = 0.08
    episode_len: int = 256  # transitions per training episode (frames = episode_len + 1)
    n_train: int = 2000
    n_val: int = 64
    p_scripted: float = 0.6  # single revisit of a target object
    p_chained: float = 0.0  # back-to-back revisits (dense memory signal); the rest are random walks
    burn_in: int = 4


@dataclass
class EvalCfg:
    gaps: list[int] = field(default_factory=lambda: [8, 16, 32, 64, 128, 256, 512])
    n_episodes: int = 128
    densities: list[float] = field(default_factory=lambda: [0.04, 0.08, 0.16])
    density_gap: int = 64
    gif_gap: int = 128
    batch: int = 32


@dataclass
class TokenizerCfg:
    channels: int = 8
    width: int = 64
    steps: int = 3000
    batch: int = 128
    lr: float = 1e-3
    probe_steps: int = 1000


@dataclass
class ModelCfg:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    local_window: int = 16
    mem_tokens: int = 8
    topk: int = 8
    ssm_expand: float = 4 / 3
    head_width: int = 64  # width of the world model's local conv head


@dataclass
class TrainCfg:
    steps: int = 6000
    batch: int = 32
    lr: float = 6e-4
    warmup: int = 200
    weight_decay: float = 0.05
    revealed_weight: float = 4.0  # loss weight of cells revealed by the last move
    object_weight: float = 1.0  # extra factor for revealed cells that contain an object
    n_train_episodes: int | None = None  # data-size ablation: use only the first n episodes
    log_every: int = 50


@dataclass
class DarkRoomCfg:
    size: int = 9
    horizon: int = 20
    n_episodes: int = 16
    hist_per_goal: int = 32
    n_test_goals: int = 16
    eval_repeats: int = 8


@dataclass
class CostCfg:
    lengths: list[int] = field(default_factory=lambda: [64, 128, 256, 512, 1024, 2048])
    batch: int = 4
    iters: int = 5


@dataclass
class ExperimentCfg:
    name: str = "main"
    data: DataCfg = field(default_factory=DataCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    tokenizer: TokenizerCfg = field(default_factory=TokenizerCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    world: TrainCfg = field(default_factory=TrainCfg)
    policy: TrainCfg = field(default_factory=TrainCfg)
    darkroom: DarkRoomCfg = field(default_factory=DarkRoomCfg)
    cost: CostCfg = field(default_factory=CostCfg)
    variants: list[str] = field(
        default_factory=lambda: ["attn1", "attn16", "attn64", "attn256", "memtok", "retrieval", "ssm", "hybrid"]
    )
    policy_variants: list[str] | None = None  # defaults to ``variants``
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    ablations: list[dict[str, Any]] = field(default_factory=list)


def _build(cls: type, raw: dict[str, Any]) -> Any:
    kwargs = {}
    names = {f.name: f for f in dataclasses.fields(cls)}
    for key, value in raw.items():
        if key not in names:
            raise KeyError(f"unknown config key {cls.__name__}.{key}")
        sub = _nested_type(cls, key)
        kwargs[key] = _build(sub, value) if sub is not None and isinstance(value, dict) else value
    return cls(**kwargs)


def _nested_type(cls: type, key: str) -> type | None:
    default = cls()
    val = getattr(default, key)
    return type(val) if dataclasses.is_dataclass(val) else None


def apply_overrides(cfg: ExperimentCfg, overrides: dict[str, Any] | list[str] | None) -> ExperimentCfg:
    """Return a copy with dotted-key overrides, e.g. {"model.d_model": 384} or ["world.steps=10"]."""
    cfg = copy.deepcopy(cfg)
    if not overrides:
        return cfg
    if isinstance(overrides, list):
        overrides = {k: yaml.safe_load(v) for k, v in (o.split("=", 1) for o in overrides)}
    for key, value in overrides.items():
        obj = cfg
        *path, last = key.split(".")
        for p in path:
            obj = getattr(obj, p)
        if not hasattr(obj, last):
            raise KeyError(f"unknown override {key}")
        setattr(obj, last, value)
    return cfg


def load_config(name_or_path: str, overrides: list[str] | dict[str, Any] | None = None) -> ExperimentCfg:
    """Load a packaged preset ("tiny", "pilot", "main") or a YAML file path."""
    path = Path(name_or_path)
    if path.suffix in {".yaml", ".yml"} and path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        text = resources.files("outofsight.configs").joinpath(f"{name_or_path}.yaml").read_text(encoding="utf-8")
    cfg = _build(ExperimentCfg, yaml.safe_load(text) or {})
    return apply_overrides(cfg, overrides)


def to_dict(cfg: Any) -> dict[str, Any]:
    return dataclasses.asdict(cfg)
