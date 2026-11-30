"""OutOfSight-2D environments (numpy + gymnasium only; no torch dependency)."""

import gymnasium as gym

from .darkroom import DarkRoomEnv, Explorer, explorer_history, goal_split, optimal_return
from .trajectories import Episode, make_episode, random_walk, scripted_revisit
from .world import (
    N_ACTIONS,
    N_IDS,
    VIEW_CELLS,
    VIEW_PX,
    OutOfSight2DEnv,
    World,
    cell_labels,
    in_view,
    random_world,
    view_cell,
)

__all__ = [
    "DarkRoomEnv",
    "Episode",
    "Explorer",
    "N_ACTIONS",
    "N_IDS",
    "OutOfSight2DEnv",
    "VIEW_CELLS",
    "VIEW_PX",
    "World",
    "cell_labels",
    "explorer_history",
    "goal_split",
    "in_view",
    "make_episode",
    "optimal_return",
    "random_walk",
    "random_world",
    "scripted_revisit",
    "view_cell",
]

for _id, _entry in (
    ("OutOfSight2D-v0", "outofsight.env.world:OutOfSight2DEnv"),
    ("OutOfSight-DarkRoom-v0", "outofsight.env.darkroom:DarkRoomEnv"),
):
    if _id not in gym.registry:
        gym.register(id=_id, entry_point=_entry)
