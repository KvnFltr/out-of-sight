"""Evaluation: object permanence (world models), in-context return (policies), compute cost.

Permanence protocol: each test episode shows a target object, hides it for exactly ``gap``
frames and brings it back at frame ``t_r``. The world model receives the true frames
0..t_r-1 and actions (teacher forcing) and predicts frame t_r. A frozen per-cell probe,
trained only on latents of real frames, reads the predicted latent at the target's view cell;
the prediction is correct iff the probe returns the target identity there (identity and
position). Oracle = the same probe on the tokenizer latent of the true frame.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from ..config import ExperimentCfg
from ..data.store import EpisodeStore
from ..env.darkroom import explorer_history, goal_split, optimal_return
from ..env.world import ACTION_DELTAS, AGENT_CELL, CELL_PX
from ..models.nets import ICLPolicy, WorldModel, count_params, frames_to_tensor, policy_inputs, tensor_to_frames
from ..train.common import Paths, write_json
from ..train.pipelines import LatentSource, build_world_model, load_tokenizer

SUITES = (("gaps", "test_gaps"), ("density", "test_density"))


@torch.no_grad()
def eval_world(cfg: ExperimentCfg, paths: Paths, model: WorldModel, job_id: str, device: torch.device | str) -> dict:
    ae, probe, meta = load_tokenizer(paths, device)
    model = model.to(device).eval()
    mean = torch.tensor(meta["mean"], device=device)[None, :, None, None]
    std = torch.tensor(meta["std"], device=device)[None, :, None, None]
    out: dict[str, Any] = {"job": job_id, "variant": model.mem.name, "n_params": count_params(model)}
    for suite, split in SUITES:
        store, lat = EpisodeStore(paths.data / f"{split}.npz"), LatentSource(paths, meta)
        tr_all, target_all = store.meta("t_reappear"), store.meta("target")
        cols: dict[str, list] = {
            k: [] for k in ("idx", "correct", "oracle_correct", "cell_mse", "oracle_cell_mse", "frame_mse")
        }
        order = np.argsort(store.lengths, kind="stable")
        for s in range(0, len(order), cfg.eval.batch):
            idx = order[s : s + cfg.eval.batch]
            L = int(store.lengths[idx].max())
            z = torch.from_numpy(lat.batch(store, idx, L)).to(device)
            a = torch.from_numpy(store.actions[idx, :L]).to(device)
            ar = torch.arange(len(idx), device=device)
            tr = torch.as_tensor(tr_all[idx], device=device)
            pred = (model(z, a)[ar, tr - 1] * std + mean).float()
            true = (z[ar, tr] * std + mean).float()
            pos = store.positions[idx, tr_all[idx]].astype(np.int64)
            cx = torch.as_tensor(target_all[idx, 0] - pos[:, 0] + AGENT_CELL, device=device)
            cy = torch.as_tensor(target_all[idx, 1] - pos[:, 1] + AGENT_CELL, device=device)
            want = torch.as_tensor(target_all[idx, 2] + 1, device=device)
            cols["correct"] += (probe(pred).argmax(1)[ar, cy, cx] == want).tolist()
            cols["oracle_correct"] += (probe(true).argmax(1)[ar, cy, cx] == want).tolist()
            gt = frames_to_tensor(
                np.stack([store.world(i).render(store.positions[i, tr_all[i]])[0] for i in idx]), device
            )
            img_p, img_o = ae.decode(pred).clamp(0, 1), ae.decode(true).clamp(0, 1)
            for b in range(len(idx)):
                ys, xs = (
                    slice(int(cy[b]) * CELL_PX, int(cy[b] + 1) * CELL_PX),
                    slice(int(cx[b]) * CELL_PX, int(cx[b] + 1) * CELL_PX),
                )
                cols["cell_mse"].append(float((img_p[b, :, ys, xs] - gt[b, :, ys, xs]).pow(2).mean()))
                cols["oracle_cell_mse"].append(float((img_o[b, :, ys, xs] - gt[b, :, ys, xs]).pow(2).mean()))
            cols["frame_mse"] += (img_p - gt).pow(2).mean(dim=(1, 2, 3)).tolist()
            cols["idx"] += idx.tolist()
        perm = np.argsort(cols["idx"])  # back to dataset order (episodes are paired across variants)
        rec = {k: np.asarray(v)[perm].tolist() for k, v in cols.items() if k != "idx"}
        rec["gap"] = store.meta("gap").tolist()
        if suite == "density":
            rec["density"] = store.meta("density").tolist()
        out[suite] = rec
        if suite == "gaps":
            _save_gif_frames(cfg, paths, model, ae, store, lat, mean, std, job_id, device)
    write_json(paths.results / "permanence" / f"{job_id}.json", out)
    return out


def _save_gif_frames(
    cfg: ExperimentCfg,
    paths: Paths,
    model: WorldModel,
    ae: torch.nn.Module,
    store: EpisodeStore,
    lat: LatentSource,
    mean: torch.Tensor,
    std: torch.Tensor,
    job_id: str,
    device: torch.device | str,
) -> None:
    gaps = store.meta("gap")
    hits = np.flatnonzero(gaps == cfg.eval.gif_gap)
    if len(hits) == 0:
        return
    i = int(hits[0])
    L, t_l, t_r = int(store.lengths[i]), int(store.meta("t_leave")[i]), int(store.meta("t_reappear")[i])
    z = torch.from_numpy(lat.batch(store, np.array([i]), L)).to(device)
    a = torch.from_numpy(store.actions[i : i + 1, :L]).to(device)
    pred = model(z, a)[0] * std + mean  # pred[t] is the model's guess of frame t + 1
    ts = list(range(max(t_l - 3, 1), t_l + 3)) + list(range(max(t_r - 3, t_l + 3), min(t_r + 4, L)))
    frames = tensor_to_frames(ae.decode(pred[[t - 1 for t in ts]].float()))
    gt = store.frames(i)[ts]
    tx, ty, _ = store.meta("target")[i]
    cell = (int(tx - store.positions[i, t_r, 0] + AGENT_CELL), int(ty - store.positions[i, t_r, 1] + AGENT_CELL))
    path = paths.results / "gif" / f"{job_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, pred=frames, gt=gt, t=np.array(ts), t_leave=t_l, t_reappear=t_r, cell=np.array(cell), gap=cfg.eval.gif_gap
    )


@torch.no_grad()
def eval_policy(
    cfg: ExperimentCfg, paths: Paths, model: ICLPolicy, job_id: str, device: torch.device | str, seed: int = 0
) -> dict:
    """Roll the policy out on held-out goals for n_episodes consecutive episodes in one context."""
    dr = cfg.darkroom
    model = model.to(device).eval()
    _, test_goals = goal_split(dr.size, dr.n_test_goals)
    goals = np.repeat(test_goals, dr.eval_repeats)
    B, E, H, c = len(goals), dr.n_episodes, dr.horizon, dr.size // 2
    T = E * H
    obs, act, rew = (torch.zeros(B, T, dtype=torch.long) for _ in range(3))
    pos = np.full((B, 2), c, dtype=np.int64)
    gen = torch.Generator().manual_seed(1000 + seed)
    for t in range(T):
        if t % H == 0:
            pos[:] = c
        obs[:, t] = torch.from_numpy(pos[:, 1] * dr.size + pos[:, 0])
        pa, pr, st = policy_inputs(act[:, : t + 1], rew[:, : t + 1], H)
        logits = model(obs[:, : t + 1].to(device), pa.to(device), pr.to(device), st.to(device))[:, -1]
        a = torch.multinomial(logits.float().softmax(-1).cpu(), 1, generator=gen).squeeze(1)
        pos = np.clip(pos + ACTION_DELTAS[a.numpy()], 0, dr.size - 1)
        act[:, t] = a
        rew[:, t] = torch.from_numpy((pos[:, 1] * dr.size + pos[:, 0]) == goals).long()
    returns = rew.view(B, E, H).sum(-1).numpy()
    out = {
        "job": job_id,
        "variant": model.mem.name,
        "n_params": count_params(model),
        "goals": goals.tolist(),
        "returns": returns.tolist(),
    }
    write_json(paths.results / "incontext" / f"{job_id}.json", out)
    return out


def reference_returns(cfg: ExperimentCfg, paths: Paths) -> dict:
    """Source algorithm (Explorer) and oracle returns on the held-out goals."""
    dr = cfg.darkroom
    _, test_goals = goal_split(dr.size, dr.n_test_goals)
    goals = np.repeat(test_goals, dr.eval_repeats)
    src = [
        explorer_history(np.random.default_rng([5, int(g), j]), dr.size, dr.horizon, int(g), dr.n_episodes)["rew"]
        .reshape(dr.n_episodes, dr.horizon)
        .sum(-1)
        .tolist()
        for j, g in enumerate(goals)
    ]
    out = {
        "goals": goals.tolist(),
        "explorer": src,
        "oracle": [optimal_return(dr.size, dr.horizon, int(g)) for g in goals],
    }
    write_json(paths.results / "incontext" / "reference.json", out)
    return out


def measure_cost(cfg: ExperimentCfg, paths: Paths, variants: list[str], device: torch.device | str) -> list[dict]:
    """Training / inference throughput and peak GPU memory of world models vs context length."""
    cc, dev = cfg.cost, torch.device(device)
    cuda = dev.type == "cuda"
    recs = []
    for v in variants:
        model = build_world_model(cfg, v).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for T in cc.lengths:
            rec: dict[str, Any] = {
                "variant": v,
                "T": T,
                "batch": cc.batch,
                "device": str(dev),
                "n_params": count_params(model),
            }
            z = torch.randn(cc.batch, T, cfg.tokenizer.channels, 8, 8, device=dev)
            a = torch.randint(0, 5, (cc.batch, T), device=dev)

            def train_step() -> None:
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=cuda):
                    loss = model(z, a).float().pow(2).mean()
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)

            def infer_step() -> None:
                with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=cuda):
                    model(z, a)

            try:
                for name, fn in (("train", train_step), ("infer", infer_step)):
                    fn()
                    if cuda:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    for _ in range(cc.iters):
                        fn()
                    if cuda:
                        torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    rec[f"{name}_tokens_per_s"] = cc.batch * T * cc.iters / dt
                    rec[f"{name}_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
                rec["oom"] = False
            except torch.cuda.OutOfMemoryError:
                rec["oom"] = True
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            recs.append(rec)
            print(f"[cost] {v} T={T} {rec}", flush=True)
        model = opt = None  # free before the next variant
        if cuda:
            torch.cuda.empty_cache()
    write_json(paths.results / "cost" / f"{dev.type}.json", recs)
    return recs
