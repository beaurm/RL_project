"""Random starting positions."""

from __future__ import annotations

import numpy as np

from .config import EnvConfig
from .state import Status, WorldState


def _sample_ring(
    random_generator: np.random.Generator, shape: tuple[int, ...], min_radius: float, max_radius: float
) -> np.ndarray:
    """Points spread evenly (by area) in a ring around (0, 0). min_radius=0 gives a disk."""
    u = random_generator.uniform(size=shape)
    radius = np.sqrt(u * (max_radius**2 - min_radius**2) + min_radius**2)
    angle = random_generator.uniform(0.0, 2 * np.pi, size=shape)
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)


def spawn(state: WorldState, config: EnvConfig, random_generator: np.random.Generator, env_indices: np.ndarray) -> None:
    """Restart the given environments in place.

    Goal: arena center, or random but at least ``goal_margin`` from the walls.
    Pursuers: anywhere within ``pursuer_spawn_radius`` of the goal (defenders start home).
    Evaders: in a ring between ``evader_spawn_min_distance`` and ``evader_spawn_max_distance``.

    Positions are clamped into the arena, so with a random goal near a wall
    some evaders may start a bit closer than the minimum. Pursuers may start
    overlapping each other; the first physics step separates them.
    """
    env_indices = np.asarray(env_indices)
    n = len(env_indices)
    if n == 0:
        return
    arena, radius = config.arena_size, config.agent_radius

    if config.goal_at_center:
        goal = np.full((n, 2), arena / 2)
    else:
        goal = random_generator.uniform(config.goal_margin, arena - config.goal_margin, size=(n, 2))

    pursuer_offsets = _sample_ring(random_generator, (n, config.n_pursuers), 0.0, config.pursuer_spawn_radius)
    evader_offsets = _sample_ring(
        random_generator, (n, config.n_evaders), config.evader_spawn_min_distance, config.evader_spawn_max_distance
    )

    state.goal_position[env_indices] = goal
    state.pursuer_positions[env_indices] = np.clip(goal[:, None, :] + pursuer_offsets, radius, arena - radius)
    state.evader_positions[env_indices] = np.clip(goal[:, None, :] + evader_offsets, radius, arena - radius)
    state.pursuer_velocities[env_indices] = 0.0
    state.evader_velocities[env_indices] = 0.0
    state.evader_status[env_indices] = Status.ACTIVE
    state.step_count[env_indices] = 0
