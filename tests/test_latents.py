import numpy as np
import torch

from outofsight.data.latents import build_latent_table, frame_latents
from outofsight.env.world import random_world
from outofsight.models.nets import ConvAutoencoder, frames_to_tensor


def test_lookup_table_matches_the_encoder_exactly():
    torch.manual_seed(0)
    ae = ConvAutoencoder(4, 8).eval()

    def encode(patches):
        with torch.no_grad():
            return ae.encode(frames_to_tensor(patches)).flatten(1).numpy()

    table = build_latent_table(encode, 12)
    world = random_world(np.random.default_rng(0), 12, 0.3)
    pos = np.array([[0, 0], [5, 7], [11, 11], [3, 9]])
    with torch.no_grad():
        ref = ae.encode(frames_to_tensor(world.render(pos))).numpy()
    assert np.allclose(frame_latents(world, pos, table), ref, atol=1e-5)
