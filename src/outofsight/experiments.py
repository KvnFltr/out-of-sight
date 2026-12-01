"""The experiment grid: every (task, variant, ablation, seed) job, queue assignment and caching.

A job is done when ``results/runs/<job_id>/done.json`` exists; rerunning a suite skips it, so
an interrupted Kaggle session resumes where it stopped.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from .config import ExperimentCfg, apply_overrides
from .train.common import Paths, get_accelerator, load_ckpt, write_json


@dataclass
class Job:
    task: str  # "world" | "policy"
    variant: str
    seed: int
    ablation: str = "main"
    overrides: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.task}-{self.variant}-{self.ablation}-s{self.seed}"


def list_jobs(cfg: ExperimentCfg) -> list[Job]:
    jobs = [Job("world", v, s) for s in cfg.seeds for v in cfg.variants]
    jobs += [Job("policy", v, s) for s in cfg.seeds for v in (cfg.policy_variants or cfg.variants)]
    for ab in cfg.ablations:
        for v in ab["variants"]:
            for s in ab.get("seeds", [0]):
                jobs.append(Job(ab.get("task", "world"), v, s, ab["name"], dict(ab.get("overrides", {}))))
    return jobs


def job_cost(cfg: ExperimentCfg, job: Job) -> float:
    """Rough relative cost, used only to balance queues across GPUs."""
    c = apply_overrides(cfg, job.overrides)
    tc = c.world if job.task == "world" else c.policy
    seq = c.data.episode_len if job.task == "world" else c.darkroom.n_episodes * c.darkroom.horizon
    slow = {"memtok": 3.0, "retrieval": 1.2, "ssm": 1.2, "hybrid": 1.2}.get(job.variant, 1.0)
    return tc.steps * tc.batch * seq * c.model.d_model**2 * c.model.n_layers * slow


def priority(job: Job) -> tuple[int, int, int]:
    """Main grid before ablations, lower seeds first, world models before policies."""
    return (job.ablation != "main", job.seed, job.task != "world")


def assign_queue(cfg: ExperimentCfg, jobs: list[Job], n_queues: int) -> list[list[Job]]:
    """Greedy balancing in priority order, so a deadline only ever cuts the least important jobs."""
    queues: list[list[Job]] = [[] for _ in range(n_queues)]
    load = [0.0] * n_queues
    for job in sorted(jobs, key=lambda j: (priority(j), -job_cost(cfg, j))):
        q = min(range(n_queues), key=lambda i: load[i])
        queues[q].append(job)
        load[q] += job_cost(cfg, job)
    return queues


def run_job(cfg: ExperimentCfg, paths: Paths, job: Job, force: bool = False) -> None:
    from .eval.evaluate import eval_policy, eval_world
    from .train.pipelines import build_policy, build_world_model, ckpt_path, train_policy, train_world

    done = paths.results / "runs" / job.id / "done.json"
    if done.exists() and not force:
        print(f"[suite] skip {job.id} (done)", flush=True)
        return
    c = apply_overrides(cfg, job.overrides)
    dev = get_accelerator().device
    ck = ckpt_path(paths, job.id)
    train, build, evaluate = (
        (train_world, build_world_model, eval_world)
        if job.task == "world"
        else (train_policy, build_policy, eval_policy)
    )
    if force or not ck.exists():
        train(c, paths, job.variant, job.seed, job.id)
    get_accelerator().wait_for_everyone()
    model = build(c, job.variant)
    meta = load_ckpt(ck, model)
    if not get_accelerator().is_main_process:
        return
    if job.task == "world":
        evaluate(c, paths, model, job.id, dev)
    else:
        evaluate(c, paths, model, job.id, dev, job.seed)
    meta = {k: v for k, v in meta.items() if k != "config"}
    write_json(
        done,
        {
            "job": job.id,
            "task": job.task,
            "variant": job.variant,
            "seed": job.seed,
            "ablation": job.ablation,
            "overrides": job.overrides,
            **meta,
        },
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_suite(
    cfg: ExperimentCfg,
    paths: Paths,
    queue: int = 0,
    n_queues: int = 1,
    force: bool = False,
    deadline: float | None = None,
) -> None:
    """Run one queue. After ``deadline`` (unix time) no new job starts; finished jobs are kept."""
    jobs = assign_queue(cfg, list_jobs(cfg), n_queues)[queue]
    print(f"[suite] queue {queue}/{n_queues}: {len(jobs)} jobs", flush=True)
    for i, job in enumerate(jobs):
        if deadline is not None and time.time() > deadline:
            print(f"[suite] deadline reached: skipping {len(jobs) - i} remaining jobs", flush=True)
            return
        print(f"[suite] ({i + 1}/{len(jobs)}) {job.id}", flush=True)
        run_job(cfg, paths, job, force)


def suite_status(cfg: ExperimentCfg, paths: Paths) -> dict[str, bool]:
    return {j.id: (paths.results / "runs" / j.id / "done.json").exists() for j in list_jobs(cfg)}


def dump_jobs(cfg: ExperimentCfg) -> str:
    return json.dumps([{"id": j.id, "cost": job_cost(cfg, j)} for j in list_jobs(cfg)], indent=1)
