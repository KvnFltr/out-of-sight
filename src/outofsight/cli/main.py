"""``oos`` command line: data, train, eval, suite, figures, all.

Examples::

    oos data --config pilot
    oos train --what tokenizer --config pilot
    oos train --memory attn --context 64 --seed 0 --config pilot
    oos eval --what permanence --memory ssm --seed 0 --config pilot
    oos suite --config main --queue 0/2          # one GPU's share of the main grid
    oos figures --config main
    accelerate launch -m outofsight.cli.main train --memory hybrid --config main   # DDP
"""

from __future__ import annotations

import argparse
from pathlib import Path

MEMORIES = ["attn", "memtok", "retrieval", "ssm", "hybrid"]


def _variant(args: argparse.Namespace) -> str:
    if getattr(args, "variant", None):
        return args.variant
    return f"attn{args.context}" if args.memory == "attn" else args.memory


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="oos", description="Out of Sight: memory benchmark for world models & policies")
    p.add_argument("--config", default="pilot", help="preset name (tiny|pilot|main) or YAML path")
    p.add_argument("--workdir", default=None, help="data/checkpoint dir (default oos_work/<config name>)")
    p.add_argument("--results", default=None, help="results dir (default results/<config name>)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override, repeatable")
    p.add_argument("--plugin", action="append", default=[], help="module or .py file registering memory variants")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("data", help="generate worlds, eval suites and Dark-Room histories")
    d.add_argument("--force", action="store_true")

    def add_model_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--memory", choices=MEMORIES, default="attn")
        sp.add_argument("--context", type=int, default=64, help="attention window (memory=attn)")
        sp.add_argument("--variant", default=None, help="shortcut, e.g. attn256 or ssm")
        sp.add_argument("--seed", type=int, default=0)

    t = sub.add_parser("train", help="train the tokenizer, a world model or a policy")
    t.add_argument("--what", choices=["tokenizer", "world", "policy"], default="world")
    add_model_args(t)

    e = sub.add_parser("eval", help="evaluate a trained model or measure cost")
    e.add_argument("--what", choices=["permanence", "incontext", "reference", "cost"], default="permanence")
    e.add_argument("--variants", default=None, help="comma-separated variants for --what cost")
    add_model_args(e)

    s = sub.add_parser("suite", help="train + evaluate every job of the config (cached)")
    s.add_argument("--queue", default="0/1", help="i/n: run the i-th of n balanced queues")
    s.add_argument("--deadline", type=float, default=None, help="unix time after which no new job starts")
    s.add_argument("--force", action="store_true")
    s.add_argument("--list", action="store_true", help="only print the job list and status")

    f = sub.add_parser("figures", help="figures, tables, LaTeX macros and hero GIF from results/")
    f.add_argument("--readme", default=None, help="also refresh the results block of this README")
    g = sub.add_parser("diagnose", help="reproducible diagnostics reported in the paper")
    g.add_argument("--what", choices=["memorization"], default="memorization")
    g.add_argument("--small", type=int, default=600, help="size of the small training pool")
    h = sub.add_parser("hub", help="write Hugging Face cards; with --upload, publish checkpoints and data")
    h.add_argument("--model-repo", default="KvnFltr/out-of-sight")
    h.add_argument("--dataset-repo", default="KvnFltr/out-of-sight-data")
    h.add_argument("--upload", action="store_true", help="requires `huggingface-cli login` beforehand")
    k = sub.add_parser("kaggle", help="everything on a Kaggle GPU session, one queue per GPU, then zips")
    k.add_argument("--hours", type=float, default=10.5, help="no new job starts after this many hours")
    a = sub.add_parser("all", help="data -> tokenizer -> suite -> reference -> cost -> figures")
    a.add_argument("--skip-cost", action="store_true")
    return p


def load_plugin(spec: str) -> None:
    """Import a module (``pkg.mod``) or a file (``path/to/mod.py``) so its registrations run."""
    import importlib
    import importlib.util

    if spec.endswith(".py"):
        s = importlib.util.spec_from_file_location(Path(spec).stem, spec)
        assert s is not None and s.loader is not None, spec
        s.loader.exec_module(importlib.util.module_from_spec(s))
    else:
        importlib.import_module(spec)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    for spec in args.plugin:
        load_plugin(spec)
    from ..config import load_config

    cfg = load_config(args.config, args.set)
    from ..train.common import Paths

    paths = Paths(Path(args.workdir or f"oos_work/{cfg.name}"), Path(args.results or f"results/{cfg.name}"))
    paths.results.mkdir(parents=True, exist_ok=True)

    if args.cmd == "hub":
        from ..hub import upload, write_cards

        if args.upload:
            upload(cfg, paths, args.model_repo, args.dataset_repo)
        else:
            for card in write_cards(cfg, paths, args.dataset_repo):
                print(card)
        return
    if args.cmd == "diagnose":
        from ..diagnostics import memorization

        memorization(cfg, paths, small=args.small)
        return
    if args.cmd == "kaggle":
        from ..kaggle import run_kaggle

        base = ["--config", args.config, "--workdir", str(paths.work), "--results", str(paths.results)]
        base += [x for s in args.set for x in ("--set", s)] + [x for p in args.plugin for x in ("--plugin", p)]
        run_kaggle(base, paths.results, paths.work, args.hours)
        return
    if args.cmd in ("data", "all"):
        from ..data.generate import generate_all

        generate_all(cfg, paths.data, force=getattr(args, "force", False))
    if args.cmd == "train":
        _train(cfg, paths, args)
    if args.cmd == "eval":
        _eval(cfg, paths, args)
    if args.cmd in ("suite", "all"):
        from ..experiments import run_suite, suite_status

        if args.cmd == "all" and not (paths.ckpt / "tokenizer.pt").exists():
            from ..train.pipelines import train_tokenizer

            train_tokenizer(cfg, paths)
        if getattr(args, "list", False):
            for job_id, done in suite_status(cfg, paths).items():
                print(("done  " if done else "todo  ") + job_id)
            return
        q, n = (int(v) for v in getattr(args, "queue", "0/1").split("/"))
        run_suite(cfg, paths, q, n, force=getattr(args, "force", False), deadline=getattr(args, "deadline", None))
    if args.cmd == "all":
        from ..eval.evaluate import measure_cost, reference_returns
        from ..train.common import get_accelerator

        reference_returns(cfg, paths)
        if not args.skip_cost:
            measure_cost(cfg, paths, cfg.variants, get_accelerator().device)
    if args.cmd in ("figures", "all"):
        from ..figures import make_all

        make_all(cfg, paths)
        if getattr(args, "readme", None):
            from ..figures import update_readme

            update_readme(Path(args.readme), cfg, paths)


def _train(cfg, paths, args) -> None:  # noqa: ANN001
    from ..experiments import Job
    from ..train.pipelines import train_policy, train_tokenizer, train_world

    if args.what == "tokenizer":
        train_tokenizer(cfg, paths, args.seed)
        return
    job = Job(args.what, _variant(args), args.seed)
    (train_world if args.what == "world" else train_policy)(cfg, paths, job.variant, job.seed, job.id)


def _eval(cfg, paths, args) -> None:  # noqa: ANN001
    from ..eval.evaluate import eval_policy, eval_world, measure_cost, reference_returns
    from ..experiments import Job
    from ..train.common import get_accelerator, load_ckpt
    from ..train.pipelines import build_policy, build_world_model, ckpt_path

    dev = get_accelerator().device
    if args.what == "reference":
        reference_returns(cfg, paths)
    elif args.what == "cost":
        measure_cost(cfg, paths, args.variants.split(",") if args.variants else cfg.variants, dev)
    elif args.what == "permanence":
        job = Job("world", _variant(args), args.seed)
        model = build_world_model(cfg, job.variant)
        load_ckpt(ckpt_path(paths, job.id), model)
        eval_world(cfg, paths, model, job.id, dev)
    else:
        job = Job("policy", _variant(args), args.seed)
        model = build_policy(cfg, job.variant)
        load_ckpt(ckpt_path(paths, job.id), model)
        eval_policy(cfg, paths, model, job.id, dev, job.seed)


if __name__ == "__main__":
    main()
