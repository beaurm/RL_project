"""Optional helper for neural-network agents: turn the world state into flat vectors.

Not used by the simulator or the scripted agents. A network needs a
fixed-length list of scaled numbers as input, which is what these build.

local_observation(state, config):  (envs, pursuers, local_observation_size)
    One vector per pursuer, from that pursuer's point of view. Lets one shared
    network control every pursuer (MAPPO-style).
global_observation(state, config): (envs, global_observation_size)
    The whole state in world coordinates, one vector per env. E.g. input for
    a centralized critic, or a single network controlling the whole team.

Scaling: positions are divided by ``arena_size`` and velocities by
``pursuer_max_speed``, so numbers stay around [-1, 1] (evader velocities can
exceed 1 when they are faster).

Local vector for pursuer i, in order:
    own position (2)                  world coordinates, so walls are visible
    own velocity (2)
    goal position - own position (2)
    for each other pursuer j != i:    relative position (2), relative velocity (2)
    for each evader k:                relative position (2), relative velocity (2), active flag (1)
"Relative" means the other agent's value minus pursuer i's. Captured / scored
evaders have their numbers zeroed and active flag 0. Use
``split_local_observation`` to unpack the vector into these named parts.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .config import EnvConfig
from .state import WorldState


def local_observation_size(config: EnvConfig) -> int:
    return 6 + 4 * (config.n_pursuers - 1) + 5 * config.n_evaders


def global_observation_size(config: EnvConfig) -> int:
    return 4 * config.n_pursuers + 5 * config.n_evaders + 3


def global_observation_bounds(config: EnvConfig) -> tuple[np.ndarray, np.ndarray]:
    """Finite bounds in the same order as ``global_observation``."""
    n_pursuers, n_evaders = config.n_pursuers, config.n_evaders
    low = np.concatenate(
        [
            np.zeros(2 * n_pursuers),
            -np.ones(2 * n_pursuers),
            np.zeros(2 * n_evaders),
            np.full(2 * n_evaders, -config.speed_ratio),
            np.zeros(n_evaders),
            np.zeros(3),
        ]
    )
    high = np.concatenate(
        [
            np.ones(2 * n_pursuers),
            np.ones(2 * n_pursuers),
            np.ones(2 * n_evaders),
            np.full(2 * n_evaders, config.speed_ratio),
            np.ones(n_evaders),
            np.ones(3),
        ]
    )
    return low.astype(np.float32), high.astype(np.float32)


@lru_cache(maxsize=None)
def _other_pursuers_index(n_pursuers: int) -> np.ndarray:
    """Row i lists every pursuer index except i."""
    rows = [[j for j in range(n_pursuers) if j != i] for i in range(n_pursuers)]
    return np.array(rows, dtype=np.int64).reshape(n_pursuers, n_pursuers - 1)


def local_observation(state: WorldState, config: EnvConfig) -> np.ndarray:
    arena, speed = config.arena_size, config.pursuer_max_speed
    n_envs, n_pursuers, _ = state.pursuer_positions.shape
    n_evaders = state.evader_positions.shape[1]
    active = state.evader_active.astype(np.float64)  # (envs, evaders)
    positions, velocities = state.pursuer_positions, state.pursuer_velocities

    own_position = positions / arena
    own_velocity = velocities / speed
    goal_relative_position = (state.goal_position[:, None, :] - positions) / arena

    # [env, i, j] = value of pursuer j minus value of pursuer i; then drop j == i
    relative_positions = positions[:, None, :, :] - positions[:, :, None, :]
    relative_velocities = velocities[:, None, :, :] - velocities[:, :, None, :]
    rows, others = np.arange(n_pursuers)[:, None], _other_pursuers_index(n_pursuers)
    relative_positions = relative_positions[:, rows, others] / arena  # (envs, pursuers, pursuers-1, 2)
    relative_velocities = relative_velocities[:, rows, others] / speed
    other_pursuers = np.concatenate([relative_positions, relative_velocities], axis=-1).reshape(n_envs, n_pursuers, -1)

    mask = active[:, None, :, None]  # zero out evaders no longer in play
    evader_positions = (state.evader_positions[:, None, :, :] - positions[:, :, None, :]) / arena * mask
    evader_velocities = (state.evader_velocities[:, None, :, :] - velocities[:, :, None, :]) / speed * mask
    active_flag = np.broadcast_to(mask, (n_envs, n_pursuers, n_evaders, 1))
    evaders = np.concatenate([evader_positions, evader_velocities, active_flag], axis=-1).reshape(
        n_envs, n_pursuers, -1
    )

    vector = np.concatenate([own_position, own_velocity, goal_relative_position, other_pursuers, evaders], axis=-1)
    return vector.astype(np.float32)


def split_local_observation(local: np.ndarray, config: EnvConfig) -> dict[str, np.ndarray]:
    """Unpack local observation vectors (envs, pursuers, size) into named parts (still scaled).

    Returns:
        own_position (envs, pursuers, 2)
        own_velocity (envs, pursuers, 2)
        goal_relative_position (envs, pursuers, 2)
        other_pursuers (envs, pursuers, pursuers-1, 4): relative position (2), relative velocity (2)
        evaders (envs, pursuers, evaders, 5): relative position (2), relative velocity (2), active flag (1)
    """
    n_envs, n_pursuers, _ = local.shape
    evaders_start = 6 + 4 * (n_pursuers - 1)
    return {
        "own_position": local[..., 0:2],
        "own_velocity": local[..., 2:4],
        "goal_relative_position": local[..., 4:6],
        "other_pursuers": local[..., 6:evaders_start].reshape(n_envs, n_pursuers, n_pursuers - 1, 4),
        "evaders": local[..., evaders_start:].reshape(n_envs, n_pursuers, config.n_evaders, 5),
    }


def global_observation(state: WorldState, config: EnvConfig) -> np.ndarray:
    arena, speed = config.arena_size, config.pursuer_max_speed
    n_envs = state.n_envs
    active = state.evader_active.astype(np.float64)
    mask = active[..., None]
    parts = [
        (state.pursuer_positions / arena).reshape(n_envs, -1),
        (state.pursuer_velocities / speed).reshape(n_envs, -1),
        (state.evader_positions / arena * mask).reshape(n_envs, -1),
        (state.evader_velocities / speed * mask).reshape(n_envs, -1),
        active,
        state.goal_position / arena,
        (state.step_count / config.max_steps)[:, None],
    ]
    return np.concatenate(parts, axis=-1).astype(np.float32)
