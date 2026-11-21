"""Physics helper functions. No environment state lives here.

Vectors are arrays whose last dimension has size 2 (x, y); every function
works on any number of leading dimensions at once.
"""

from __future__ import annotations

import numpy as np

EPSILON = 1e-9  # guards against division by zero


def length(vectors: np.ndarray) -> np.ndarray:
    return np.linalg.norm(vectors, axis=-1)


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale vectors to length 1; zero vectors stay zero."""
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.where(lengths > EPSILON, vectors / np.maximum(lengths, EPSILON), 0.0)


def clip_length(vectors: np.ndarray, max_length: float | np.ndarray) -> np.ndarray:
    """Shrink vectors so their length is at most max_length (direction kept)."""
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors * np.minimum(1.0, max_length / np.maximum(lengths, EPSILON))


def action_to_unit_disk(actions: np.ndarray) -> np.ndarray:
    """Map raw actions in [-1, 1] x [-1, 1] to vectors of length <= 1.

    Clipping the length (rather than using the square directly) means diagonal
    commands are not 1.41x stronger than straight ones.
    """
    return clip_length(np.clip(actions, -1.0, 1.0), 1.0)


def integrate(
    positions: np.ndarray, velocities: np.ndarray, accelerations: np.ndarray, max_speed: float, time_step: float
) -> tuple[np.ndarray, np.ndarray]:
    """Advance one physics step: acceleration -> velocity (capped at max_speed) -> position."""
    velocities = clip_length(velocities + accelerations * time_step, max_speed)
    positions = positions + velocities * time_step
    return positions, velocities


def apply_walls(
    positions: np.ndarray, velocities: np.ndarray, arena_size: float, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Keep bodies inside the arena and cancel the part of their velocity pointing into a wall."""
    low, high = radius, arena_size - radius
    below, above = positions < low, positions > high
    positions = np.clip(positions, low, high)
    velocities = np.where((below & (velocities < 0)) | (above & (velocities > 0)), 0.0, velocities)
    return positions, velocities


def resolve_collisions(
    positions: np.ndarray, velocities: np.ndarray, radius: float, bounciness: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separate overlapping disks (equal masses) in one pass over all pairs.

    Overlapping pairs are pushed apart equally along the line joining their
    centers, and the part of their relative velocity bringing them together is
    removed (bounciness=0) or reversed (bounciness=1). Total momentum is
    unchanged. In a pile-up of 3+ bodies a small overlap may remain, which is
    fine at our densities.

    Args:
        positions, velocities: (envs, bodies, 2)
    Returns:
        new positions, new velocities, and number of touching pairs per env (envs,).
    """
    n_envs, n_bodies, _ = positions.shape
    if n_bodies < 2:
        return positions, velocities, np.zeros(n_envs, dtype=np.int64)

    offset = positions[:, :, None, :] - positions[:, None, :, :]  # [env, i, j] = position_i - position_j
    distance = length(offset)  # (envs, bodies, bodies)

    # Direction from j to i. If two bodies are exactly on top of each other,
    # fall back to +x / -x so they still separate.
    index = np.arange(n_bodies)
    sign = np.sign(index[:, None] - index[None, :]).astype(float)
    fallback_direction = np.stack([sign, np.zeros_like(sign)], axis=-1)
    direction = np.where(
        distance[..., None] > EPSILON, offset / np.maximum(distance, EPSILON)[..., None], fallback_direction
    )

    touching = (distance < 2 * radius) & ~np.eye(n_bodies, dtype=bool)
    overlap = np.where(touching, 2 * radius - distance, 0.0)
    positions = positions + 0.5 * (overlap[..., None] * direction).sum(axis=2)

    relative_velocity = velocities[:, :, None, :] - velocities[:, None, :, :]  # velocity_i - velocity_j
    closing_speed = (relative_velocity * direction).sum(axis=-1)  # negative means moving toward each other
    impulse = np.where(touching & (closing_speed < 0), -0.5 * (1.0 + bounciness) * closing_speed, 0.0)
    velocities = velocities + (impulse[..., None] * direction).sum(axis=2)

    n_touching_pairs = np.triu(touching, k=1).sum(axis=(1, 2))
    return positions, velocities, n_touching_pairs


def closest_approach(start_a: np.ndarray, end_a: np.ndarray, start_b: np.ndarray, end_b: np.ndarray) -> np.ndarray:
    """Smallest distance between two points that each move in a straight line from start to end.

    Used for capture / goal checks so a fast evader cannot jump over a
    capture radius between two physics steps.
    """
    start_offset = start_a - start_b
    offset_change = (end_a - end_b) - start_offset
    change_squared = (offset_change * offset_change).sum(axis=-1)
    fraction = np.clip(-(start_offset * offset_change).sum(axis=-1) / np.maximum(change_squared, EPSILON), 0.0, 1.0)
    return length(start_offset + fraction[..., None] * offset_change)
