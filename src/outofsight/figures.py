"""Figures, tables, pre-registered comparisons, LaTeX macros and the hero GIF, all from results/.

Nothing here invents a number: every value is read from the JSON written by the evaluators.
Variants keep one colour everywhere (colour follows the entity); controls are grey/black.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import ExperimentCfg  # noqa: E402
from .eval.stats import bootstrap_ci, bootstrap_diff_ci  # noqa: E402
from .train.common import Paths, write_json  # noqa: E402

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
CONTROL = "#8a8985"
LONG_MEMORY = ("memtok", "retrieval", "ssm", "hybrid")
LABELS = {"attn1": "no memory", "memtok": "memory tokens", "retrieval": "retrieval", "ssm": "SSM", "hybrid": "hybrid"}


def label(v: str) -> str:
    return LABELS.get(v, f"attention-{v[4:]}" if v.startswith("attn") else v)


def ordered(variants: list[str]) -> list[str]:
    """attn by window, then long-memory variants; the no-memory control first."""
    attn = sorted((v for v in variants if v.startswith("attn")), key=lambda v: int(v[4:]))
    return attn + [v for v in LONG_MEMORY if v in variants] + sorted(set(variants) - set(attn) - set(LONG_MEMORY))


def style(v: str, all_variants: list[str]) -> dict[str, Any]:
    if v == "attn1":
        return {"color": CONTROL, "marker": "o", "linestyle": "--"}
    others = [x for x in ordered(all_variants) if x != "attn1"]
    i = others.index(v) % len(PALETTE)
    return {"color": PALETTE[i], "marker": MARKERS[i], "linestyle": "-"}


def _setup() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "lines.linewidth": 2,
            "lines.markersize": 5,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- loading


def load_runs(paths: Paths, kind: str) -> dict[tuple[str, str], list[dict]]:
    """{(ablation, variant): [result per seed]} for kind in {permanence, incontext}."""
    out: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for f in sorted((paths.results / kind).glob("*.json")):
        if f.stem == "reference":
            continue
        m = re.match(r"(world|policy)-(.+)-(.+)-s(\d+)$", f.stem)
        if m:
            res = json.loads(f.read_text(encoding="utf-8"))
            res["seed"] = int(m.group(4))
            out[(m.group(3), m.group(2))].append(res)
    return out


def by_gap(runs: list[dict], key: str, suite: str = "gaps", group: str = "gap") -> dict[float, list[np.ndarray]]:
    out: dict[float, list[np.ndarray]] = defaultdict(list)
    for r in sorted(runs, key=lambda r: r["seed"]):
        g = np.asarray(r[suite][group])
        vals = np.asarray(r[suite][key], dtype=np.float64)
        for k in np.unique(g):
            out[float(k)].append(vals[g == k])
    return dict(sorted(out.items()))


# ----------------------------------------------------------------------------- figures


def fig_permanence(
    cfg: ExperimentCfg,
    perm: dict,
    out: Path,
    key: str = "correct",
    name: str = "permanence_vs_gap",
    ylabel: str = "reappearance accuracy",
) -> dict:
    main = {v: runs for (ab, v), runs in perm.items() if ab == "main"}
    variants = ordered(list(main))
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    table: dict[str, dict[float, tuple[float, float, float]]] = {}
    for v in variants:
        stats = {k: bootstrap_ci(g) for k, g in by_gap(main[v], key).items()}
        table[v] = stats
        ks = np.array(list(stats))
        m, lo, hi = (np.array([s[i] for s in stats.values()]) for i in range(3))
        st = style(v, variants)
        ax.plot(ks, m, label=label(v), **st)
        ax.fill_between(ks, lo, hi, color=st["color"], alpha=0.15, linewidth=0)
    if variants and key == "correct":
        orc = {k: bootstrap_ci(g) for k, g in by_gap(main[variants[0]], "oracle_correct").items()}
        ax.plot(
            list(orc),
            [s[0] for s in orc.values()],
            color=INK,
            linestyle=":",
            linewidth=1.5,
            label="oracle (true frame)",
        )
        table["oracle"] = orc
    ax.axvline(cfg.data.episode_len, color=INK2, linewidth=1, linestyle=(0, (1, 3)))
    ax.text(cfg.data.episode_len, ax.get_ylim()[1], " training length", color=INK2, fontsize=7, va="top")
    ax.set_xscale("log", base=2)
    gaps = sorted(cfg.eval.gaps)
    ax.set_xticks(gaps, [str(k) for k in gaps])
    ax.minorticks_off()
    ax.set_xlabel("frames out of view (gap k)")
    ax.set_ylabel(ylabel)
    if key == "correct":
        ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    _save(fig, out, name)
    return table


def fig_density(cfg: ExperimentCfg, perm: dict, out: Path) -> dict:
    main = {v: runs for (ab, v), runs in perm.items() if ab == "main"}
    variants = ordered(list(main))
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    table = {}
    for v in variants:
        stats = {k: bootstrap_ci(g) for k, g in by_gap(main[v], "correct", "density", "density").items()}
        table[v] = stats
        st = style(v, variants)
        xs = list(stats)
        ax.errorbar(
            xs,
            [s[0] for s in stats.values()],
            yerr=[[s[0] - s[1] for s in stats.values()], [s[2] - s[0] for s in stats.values()]],
            label=label(v),
            capsize=2,
            **st,
        )
    ax.set_xlabel(f"object density (distractors), gap k = {cfg.eval.density_gap}")
    ax.set_ylabel("reappearance accuracy")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    _save(fig, out, "interference_vs_density")
    return table


def fig_incontext(cfg: ExperimentCfg, ic: dict, ref: dict | None, out: Path) -> dict:
    main = {v: runs for (ab, v), runs in ic.items() if ab == "main"}
    variants = ordered(list(main))
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    table = {}
    for v in variants:
        per_seed = [np.asarray(r["returns"], dtype=np.float64) for r in sorted(main[v], key=lambda r: r["seed"])]
        stats = [bootstrap_ci([s[:, e] for s in per_seed]) for e in range(per_seed[0].shape[1])]
        table[v] = stats
        st = style(v, variants)
        x = np.arange(1, len(stats) + 1)
        ax.plot(x, [s[0] for s in stats], label=label(v), **st)
        ax.fill_between(x, [s[1] for s in stats], [s[2] for s in stats], color=st["color"], alpha=0.15, linewidth=0)
    if ref:
        src = np.asarray(ref["explorer"], dtype=np.float64)
        x = np.arange(1, src.shape[1] + 1)
        ax.plot(x, src.mean(0), color=INK2, linewidth=1.5, linestyle="-.", label="source algorithm")
        ax.axhline(float(np.mean(ref["oracle"])), color=INK, linestyle=":", linewidth=1.5, label="oracle")
        table["explorer"] = [bootstrap_ci([src[:, e]]) for e in range(src.shape[1])]
        table["oracle"] = float(np.mean(ref["oracle"]))
    ax.set_xlabel("episode within one context (held-out goals, no weight updates)")
    ax.set_ylabel("return")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    _save(fig, out, "incontext_return")
    return table


def fig_cost(cost: list[dict], out: Path, device: str) -> None:
    variants = ordered(sorted({r["variant"] for r in cost}))
    panels = [("train_tokens_per_s", "training throughput (tokens/s)")]
    if any(r.get("train_peak_mb") for r in cost):
        panels.append(("train_peak_mb", "peak training memory (MB)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels) / 1.4, 3.0), squeeze=False)
    for ax, (key, ylab) in zip(axes[0], panels, strict=False):
        for v in variants:
            pts = [(r["T"], r[key]) for r in cost if r["variant"] == v and not r.get("oom") and r.get(key)]
            if pts:
                ax.plot(*zip(*pts, strict=False), label=label(v), **style(v, variants))
            ooms = [r["T"] for r in cost if r["variant"] == v and r.get("oom")]
            if ooms:
                ax.plot(
                    ooms,
                    [ax.get_ylim()[1]] * len(ooms),
                    linestyle="none",
                    marker="x",
                    color=style(v, variants)["color"],
                )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("context length T (frames)")
        ax.set_ylabel(ylab)
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.suptitle(f"compute cost on {device}", fontsize=9, color=INK2)
    _save(fig, out, f"cost_{device}")


def fig_ablations(cfg: ExperimentCfg, perm: dict, out: Path) -> dict:
    """Accuracy at the largest in-training gap for each ablation group (size, data)."""
    table: dict[str, Any] = {}
    groups = defaultdict(dict)
    for ab in cfg.ablations:
        groups[ab.get("group", ab["name"])][ab["name"]] = ab
    k_star = max(k for k in cfg.eval.gaps if k <= cfg.data.episode_len)
    for group, abls in groups.items():

        def x_of(name: str, v: str) -> float:
            if group == "size":  # measured parameter count, in millions
                return perm[(name, v)][0]["n_params"] / 1e6
            if name == "main":
                return float(cfg.data.n_train if group == "data" else 0)
            return float(abls[name].get("x", 0))

        fig, ax = plt.subplots(figsize=(4.5, 3.0))
        variants = ordered(sorted({v for ab in abls.values() for v in ab["variants"]}))
        table[group] = {}
        for v in variants:
            pts = []
            for name, ab in abls.items():
                if v in ab["variants"] and (name, v) in perm:
                    pts.append((x_of(name, v), bootstrap_ci(by_gap(perm[(name, v)], "correct")[float(k_star)])))
            if group in ("size", "data") and ("main", v) in perm:
                pts.append((x_of("main", v), bootstrap_ci(by_gap(perm[("main", v)], "correct")[float(k_star)])))
            pts.sort(key=lambda p: p[0])
            if not pts:
                continue
            table[group][v] = pts
            st = style(v, variants)
            ax.errorbar(
                [p[0] for p in pts],
                [p[1][0] for p in pts],
                yerr=[[p[1][0] - p[1][1] for p in pts], [p[1][2] - p[1][0] for p in pts]],
                label=label(v),
                capsize=2,
                **st,
            )
        ax.set_xscale("log", base=2)
        ax.set_xlabel({"size": "parameters (millions)", "data": "training episodes"}.get(group, group))
        ax.set_ylabel(f"accuracy at k = {k_star}")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=8)
        _save(fig, out, f"ablation_{group}")
    return table


# ----------------------------------------------------------------------------- GIF


def make_gif(paths: Paths, variants: list[str], out: Path, seed: int = 0) -> Path | None:
    from PIL import Image, ImageDraw

    blobs = {v: paths.results / "gif" / f"world-{v}-main-s{seed}.npz" for v in variants}
    blobs = {v: np.load(p) for v, p in blobs.items() if p.exists()}
    if not blobs:
        return None
    first = next(iter(blobs.values()))
    gt, ts, t_r, cell = first["gt"], first["t"], int(first["t_reappear"]), first["cell"]
    gap = int(first["gap"])
    cols = [("ground truth", gt)] + [(label(v), b["pred"]) for v, b in blobs.items()]
    scale, pad, head = 3, 6, 18
    W = len(cols) * (64 * scale + pad) + pad
    H = 64 * scale + head + 2 * pad + 14
    frames, durations = [], []
    for j, t in enumerate(ts):
        img = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(img)
        for c, (name, arr) in enumerate(cols):
            x0 = pad + c * (64 * scale + pad)
            d.text((x0, 3), name, fill=INK)
            img.paste(Image.fromarray(arr[j]).resize((64 * scale, 64 * scale), Image.NEAREST), (x0, head))
            if t >= t_r:
                cx, cy = int(cell[0]), int(cell[1])
                d.rectangle(
                    [
                        x0 + cx * 8 * scale,
                        head + cy * 8 * scale,
                        x0 + (cx + 1) * 8 * scale - 1,
                        head + (cy + 1) * 8 * scale - 1,
                    ],
                    outline=(227, 73, 72),
                    width=2,
                )
        status = (
            "target in view"
            if t < int(first["t_leave"])
            else (f"out of view for {gap} frames" if t < t_r else "target is back: does the model remember it?")
        )
        d.text((pad, H - 14), f"frame {t}: {status}", fill=INK2)
        frames.append(img)
        durations.append(1500 if t == t_r else 450)
        if j + 1 < len(ts) and ts[j + 1] - t > 1:  # skipped middle of the gap
            card = Image.new("RGB", (W, H), "white")
            ImageDraw.Draw(card).text((W // 2 - 90, H // 2), f"... {ts[j + 1] - t - 1} frames later ...", fill=INK)
            frames.append(card)
            durations.append(900)
    path = out / "hero.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    return path


# ----------------------------------------------------------------------------- macros & tables


_DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def macro_name(*parts: object) -> str:
    out = "oos"
    for p in parts:
        s = str(p).replace(".", "p")
        out += "".join(
            _DIGITS[int(ch)] if ch.isdigit() else ch.upper() if i == 0 else ch for i, ch in enumerate(s) if ch.isalnum()
        )
    return out


def write_macros(path: Path, values: dict[str, float | int | str]) -> None:
    lines = ["% Auto-generated by `oos figures` from results/. Do not edit by hand."]
    for name, v in sorted(values.items()):
        txt = f"{v:.2f}" if isinstance(v, float) else str(v)
        lines.append(f"\\newcommand{{\\{name}}}{{{txt}}}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_all(cfg: ExperimentCfg, paths: Paths) -> dict:
    _setup()

    def mname(*parts: object) -> str:  # \oos<Config>...: pilot and main macros can coexist
        return macro_name(cfg.name, *parts)

    figs = paths.results / "figures"
    summary: dict[str, Any] = {"config": cfg.name}
    macros: dict[str, float | int | str] = {}
    perm = load_runs(paths, "permanence")
    ic = load_runs(paths, "incontext")
    ref_path = paths.results / "incontext" / "reference.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else None

    if any(ab == "main" for ab, _ in perm):
        acc = fig_permanence(cfg, perm, figs)
        fig_permanence(
            cfg, perm, figs, key="cell_mse", name="pixel_error_vs_gap", ylabel="pixel MSE on the target cell"
        )
        summary["permanence"] = {v: {str(k): s for k, s in t.items()} for v, t in acc.items()}
        for v, t in acc.items():
            for k, (m, lo, hi) in t.items():
                macros[mname("Acc", v, "K", int(k))] = m
                macros[mname("Acc", v, "K", int(k), "Lo")] = lo
                macros[mname("Acc", v, "K", int(k), "Hi")] = hi
        if any("density" in r for runs in perm.values() for r in runs):
            summary["density"] = {v: {str(k): s for k, s in t.items()} for v, t in fig_density(cfg, perm, figs).items()}
        summary["prereg_permanence"] = prereg_permanence(cfg, perm)
        for name, (d, lo, hi) in summary["prereg_permanence"].items():
            macros[mname("Diff", name)] = d
            macros[mname("Diff", name, "Lo")] = lo
            macros[mname("Diff", name, "Hi")] = hi
        n_params = {v: runs[0]["n_params"] for (ab, v), runs in perm.items() if ab == "main"}
        summary["n_params_world"] = n_params
        for v, n in n_params.items():
            macros[mname("Params", v)] = f"{n / 1e6:.1f}M"
        write_tables(paths, acc, n_params)
        make_gif(paths, ordered(n_params), figs)
    if any(ab == "main" for ab, _ in ic):
        t = fig_incontext(cfg, ic, ref, figs)
        summary["incontext"] = {v: s for v, s in t.items()}
        for v, s in t.items():
            if isinstance(s, list):
                macros[mname("Icl", v, "First")] = s[0][0]
                macros[mname("Icl", v, "Last")] = s[-1][0]
        if ref:
            macros[mname("Icl", "Oracle")] = float(np.mean(ref["oracle"]))
        summary["prereg_incontext"] = prereg_incontext(ic)
        for name, (d, lo, hi) in summary["prereg_incontext"].items():
            macros[mname("Diff", name)] = d
            macros[mname("Diff", name, "Lo")] = lo
            macros[mname("Diff", name, "Hi")] = hi
    if cfg.ablations and perm:
        summary["ablations"] = fig_ablations(cfg, perm, figs)
    for dev in ("cuda", "cpu"):
        f = paths.results / "cost" / f"{dev}.json"
        if f.exists():
            cost = json.loads(f.read_text(encoding="utf-8"))
            fig_cost(cost, figs, dev)
            summary[f"cost_{dev}"] = cost
    mem = paths.results / "diagnostics" / "memorization.json"
    if mem.exists():
        d = json.loads(mem.read_text(encoding="utf-8"))
        summary["memorization"] = d
        for n, r in d["pools"].items():
            macros[mname("Mem", "Pool", n, "Epochs")] = r["epochs"]
            for split in ("train", "test"):
                macros[mname("Mem", "Pool", n, split, "Recall")] = r[split]["recall"]
                macros[mname("Mem", "Pool", n, split, "Mse")] = r[split]["latent_mse_at_reappearance"]
    write_macros(paths.results / "macros.tex", macros)
    write_json(paths.results / "summary.json", summary)
    return summary


def prereg_permanence(cfg: ExperimentCfg, perm: dict) -> dict[str, tuple[float, float, float]]:
    """Pre-registered comparisons (README): paired differences in reappearance accuracy."""
    main = {v: runs for (ab, v), runs in perm.items() if ab == "main"}
    out = {}

    def diff(a: str, b: str, k: int) -> tuple[float, float, float] | None:
        if a in main and b in main:
            ga, gb = by_gap(main[a], "correct"), by_gap(main[b], "correct")
            if float(k) in ga and float(k) in gb:
                return bootstrap_diff_ci(ga[float(k)], gb[float(k)])
        return None

    long_gaps = [k for k in cfg.eval.gaps if k > cfg.model.local_window * 2]
    for v in LONG_MEMORY:
        for k in long_gaps:
            r = diff(v, "attn1", k)
            if r:
                out[f"{v}-vs-attn1-k{k}"] = r
    windows = sorted(int(v[4:]) for v in main if v.startswith("attn") and v != "attn1")
    for w in windows:
        for k in cfg.eval.gaps:
            if k > 2 * w:
                r = diff(f"attn{w}", "attn1", k)
                if r:
                    out[f"attn{w}-vs-attn1-k{k}"] = r
    dens = sorted(cfg.eval.densities)
    for v, runs in main.items():  # interference: same models, different episode sets
        if len(dens) >= 2 and all("density" in r for r in runs):
            g = by_gap(runs, "correct", "density", "density")
            if float(dens[-1]) in g and float(dens[0]) in g:
                out[f"{v}-density-high-minus-low"] = bootstrap_diff_ci(
                    g[float(dens[-1])], g[float(dens[0])], same_models=True, paired_episodes=False
                )
    return out


def prereg_incontext(ic: dict) -> dict[str, tuple[float, float, float]]:
    """Improvement from the first to the last episode within one context, per variant."""
    out = {}
    for (ab, v), runs in ic.items():
        if ab != "main":
            continue
        per_seed = [np.asarray(r["returns"], dtype=np.float64) for r in sorted(runs, key=lambda r: r["seed"])]
        out[f"icl-{v}-last-minus-first"] = bootstrap_diff_ci(
            [s[:, -1] for s in per_seed], [s[:, 0] for s in per_seed], same_models=True
        )
    return out


def write_tables(paths: Paths, acc: dict, n_params: dict[str, int]) -> None:
    variants = [v for v in ordered([v for v in acc if v != "oracle"])]
    gaps = sorted({k for v in variants for k in acc[v]})
    md = ["| variant | params | " + " | ".join(f"k={int(k)}" for k in gaps) + " |", "|---|---|" + "---|" * len(gaps)]
    tex = [
        "\\begin{tabular}{l r " + "c" * len(gaps) + "}",
        "\\toprule",
        "variant & params & " + " & ".join(f"$k{{=}}{int(k)}$" for k in gaps) + " \\\\",
        "\\midrule",
    ]
    for v in variants + (["oracle"] if "oracle" in acc else []):
        cells = [f"{acc[v][k][0]:.2f}" if k in acc[v] else "-" for k in gaps]
        cells_ci = [
            f"{acc[v][k][0]:.2f} [{acc[v][k][1]:.2f}, {acc[v][k][2]:.2f}]" if k in acc[v] else "-" for k in gaps
        ]
        p = f"{n_params[v] / 1e6:.1f}M" if v in n_params else "-"
        md.append(f"| {label(v)} | {p} | " + " | ".join(cells_ci) + " |")
        tex.append(f"{label(v)} & {p} & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (paths.results / "table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (paths.results / "table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def readme_block(cfg: ExperimentCfg, paths: Paths) -> str:
    """Markdown results block for the README, built only from files under results/."""
    rel = paths.results.as_posix()
    summary = json.loads((paths.results / "summary.json").read_text(encoding="utf-8"))
    seeds = len(cfg.seeds)
    lines = [
        f"*Config `{cfg.name}`: {seeds} seed(s), d={cfg.model.d_model}, {cfg.model.n_layers} layers, "
        f"{cfg.data.episode_len}-frame training episodes. Shaded bands and brackets: 95% bootstrap CIs.*",
        "",
        f"![Reappearance accuracy vs gap]({rel}/figures/permanence_vs_gap.png)",
        "",
        "Reappearance accuracy (probe reads the right identity in the right cell), by gap *k*:",
        "",
        (paths.results / "table.md").read_text(encoding="utf-8").strip(),
    ]
    if (paths.results / "figures" / "incontext_return.png").exists():
        lines += ["", f"![In-context return per episode]({rel}/figures/incontext_return.png)"]
    if "prereg_incontext" in summary:
        lines += [
            "",
            "| policy | return, episode 1 | return, last episode | last - first [95% CI] |",
            "|---|---|---|---|",
        ]
        for v in ordered([k for k in summary["incontext"] if k not in ("explorer", "oracle")]):
            s = summary["incontext"][v]
            d, lo, hi = summary["prereg_incontext"][f"icl-{v}-last-minus-first"]
            lines.append(f"| {label(v)} | {s[0][0]:.2f} | {s[-1][0]:.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        if "oracle" in summary["incontext"]:
            lines.append(f"| oracle (shortest path) | | {summary['incontext']['oracle']:.2f} | |")
    for dev in ("cuda", "cpu"):
        if (paths.results / "figures" / f"cost_{dev}.png").exists():
            lines += ["", f"![Compute cost vs context length]({rel}/figures/cost_{dev}.png)"]
    return "\n".join(lines)


def update_readme(readme: Path, cfg: ExperimentCfg, paths: Paths) -> None:
    text = readme.read_text(encoding="utf-8")
    block = readme_block(cfg, paths)
    text = re.sub(
        r"(<!-- RESULTS -->\n).*?(\n<!-- /RESULTS -->)", lambda m: m.group(1) + block + m.group(2), text, flags=re.S
    )
    gif = paths.results / "figures" / "hero.gif"
    if gif.exists():
        text = re.sub(r"\]\([^)]*hero\.gif\)", f"]({gif.as_posix()})", text)
    readme.write_text(text, encoding="utf-8")
