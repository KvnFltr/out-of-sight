"""Exact tokenizer latents by table lookup.

The tokenizer encodes every 8x8-pixel cell independently (stride-8 conv + 1x1 convs), and a
cell's pixels depend only on its floor colour (a function of world position) and its content
(empty or one of 24 objects). So the latent of any frame is a gather from a table indexed by
(padded world cell, content). Building the table costs one encoder pass over ~60k patches;
afterwards encoding is free. This lets training draw from a pool of 10^4-10^5 procedural
worlds without caching latents, so no world is seen often enough to be memorised.
"""

from __future__ import annotations

import numpy as np

from ..env.world import COLORS, N_COLORS, N_IDS, SHAPE_MASKS, World, padded_floor


def cell_patches(size: int) -> np.ndarray:
    """uint8 (S, S, 1 + N_IDS, 8, 8, 3): every padded cell with every possible content."""
    floor = padded_floor(size)[:, :, None, None, :]  # (S, S, 1, 1, 3)
    S = floor.shape[0]
    out = np.empty((S, S, 1 + N_IDS, 8, 8, 3), dtype=np.float32)
    out[:, :, 0] = floor
    for k in range(N_IDS):
        mask = SHAPE_MASKS[k // N_COLORS][None, None, :, :, None]
        out[:, :, k + 1] = np.where(mask, COLORS[k % N_COLORS], floor)
    return (out * 255.0 + 0.5).astype(np.uint8)  # identical quantisation to World.render


def build_latent_table(encode, size: int, batch: int = 8192) -> np.ndarray:  # noqa: ANN001
    """float32 (S, S, 1 + N_IDS, C); ``encode`` maps uint8 patches (P, 8, 8, 3) to (P, C)."""
    patches = cell_patches(size)
    flat = patches.reshape(-1, 8, 8, 3)
    lat = np.concatenate([encode(flat[i : i + batch]) for i in range(0, len(flat), batch)])
    return lat.reshape(*patches.shape[:3], -1).astype(np.float32)


def frame_latents(world: World, positions: np.ndarray, table: np.ndarray, with_objects: bool = False):  # noqa: ANN201
    """(T, C, 8, 8) latents of the views at ``positions`` (void cells use content 0 = black).

    With ``with_objects`` also returns the (T, 8, 8) bool mask of cells holding an object.
    """
    iy, ix = world._window(positions)
    ids = world._ids[iy, ix]
    lat = table[iy, ix, np.where(ids >= 0, ids + 1, 0)].transpose(0, 3, 1, 2)
    return (lat, ids >= 0) if with_objects else lat
