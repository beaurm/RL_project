"""Small helpers shared by scripted controllers (evaders and scripted pursuer agents)."""

from __future__ import annotations

import numpy as np

from .physics import clip_length, length


def velocity_command(
    velocity: np.ndarray, desired_velocity: np.ndarray, max_acceleration: float, time_step: float
) -> np.ndarray:
    """Acceleration command (length <= 1) that tries to reach ``desired_velocity`` within one control step."""
    return clip_length((desired_velocity - velocity) / (time_step * max_acceleration), 1.0)


def nearest_active_evader(
    pursuer_positions: np.ndarray, evader_positions: np.ndarray, evader_active: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For each pursuer, the index of the closest evader still in play.

    Returns:
        target_index (envs, pursuers), has_target (envs, pursuers) bool (False when no evader is active).
    """
    distance = length(pursuer_positions[:, :, None, :] - evader_positions[:, None, :, :])  # (envs, pursuers, evaders)
    distance = np.where(evader_active[:, None, :], distance, np.inf)
    target_index = distance.argmin(axis=-1)
    has_target = np.isfinite(distance.min(axis=-1))
    return target_index, has_target


def assign_evaders(
    pursuer_positions: np.ndarray, evader_positions: np.ndarray, evader_active: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy 1-to-1 assignment covering every active evader first; extra pursuers assist their nearest."""
    n_envs, n_pursuers, _ = pursuer_positions.shape
    n_evaders = evader_positions.shape[1]
    distance = length(pursuer_positions[:, :, None, :] - evader_positions[:, None, :, :])
    distance = np.where(evader_active[:, None, :], distance, np.inf)

    target_index = np.zeros((n_envs, n_pursuers), dtype=np.int64)
    has_target = np.zeros((n_envs, n_pursuers), dtype=bool)
    for env in range(n_envs):
        distances = distance[env]
        available_pursuers = np.ones(n_pursuers, dtype=bool)
        available_evaders = evader_active[env].copy()
        for _ in range(min(n_pursuers, n_evaders)):
            masked = np.where(available_pursuers[:, None] & available_evaders[None, :], distances, np.inf)
            pair_index = int(masked.argmin())
            if not np.isfinite(masked.flat[pair_index]):
                break
            pursuer_index, evader_index = divmod(pair_index, n_evaders)
            target_index[env, pursuer_index] = evader_index
            has_target[env, pursuer_index] = True
            available_pursuers[pursuer_index] = False
            available_evaders[evader_index] = False
        for pursuer_index in np.flatnonzero(available_pursuers):
            evader_index = int(distances[pursuer_index].argmin())
            if np.isfinite(distances[pursuer_index, evader_index]):
                target_index[env, pursuer_index] = evader_index
                has_target[env, pursuer_index] = True
    return target_index, has_target


def select_by_index(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """values (envs, evaders, 2), indices (envs, k) -> values[env, indices[env, k]] with shape (envs, k, 2)."""
    expanded = np.broadcast_to(indices[..., None], indices.shape + (values.shape[-1],))
    return np.take_along_axis(values, expanded, axis=1)
