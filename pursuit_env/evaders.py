"""Scripted evader behaviours. Part of the environment: picked by name via
``EnvConfig.evader_policy`` (``--evader`` on the command line).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .config import EnvConfig
from .physics import EPSILON, length, normalize
from .state import WorldState
from .steering import velocity_command


class Evader(ABC):
    """Controls the whole evader team. Reads the world state and returns
    acceleration commands of length <= 1, shape (envs, evaders, 2)."""

    @abstractmethod
    def act(self, state: WorldState, config: EnvConfig, random_generator: np.random.Generator) -> np.ndarray: ...


class GoalSeeker(Evader):
    """Head straight for the goal at max speed, ignoring pursuers."""

    def act(self, state: WorldState, config: EnvConfig, random_generator: np.random.Generator) -> np.ndarray:
        desired = normalize(state.goal_position[:, None, :] - state.evader_positions) * config.evader_max_speed
        return velocity_command(state.evader_velocities, desired, config.evader_max_acceleration, config.time_step)


class PotentialFieldEvader(Evader):
    """Pulled toward the goal, pushed away from nearby pursuers.

    direction = goal_weight * (unit vector toward goal)
              + repel_weight * sum over pursuers of max(0, 1/distance - 1/repel_radius) * (unit vector away from pursuer)
    and the evader flies in that direction at max speed.

    Known limitation: a pursuer sitting exactly between the evader and the goal
    can cancel the pull and make the evader stall or wobble.
    """

    def __init__(self, goal_weight: float = 1.0, repel_weight: float = 1.0, repel_radius: float = 2.0):
        self.goal_weight = goal_weight
        self.repel_weight = repel_weight
        self.repel_radius = repel_radius

    def act(self, state: WorldState, config: EnvConfig, random_generator: np.random.Generator) -> np.ndarray:
        pull = self.goal_weight * normalize(state.goal_position[:, None, :] - state.evader_positions)

        away = state.evader_positions[:, :, None, :] - state.pursuer_positions[:, None, :, :]  # (envs, evaders, pursuers, 2)
        distance = length(away)
        strength = self.repel_weight * np.clip(
            1.0 / np.maximum(distance, EPSILON) - 1.0 / self.repel_radius, 0.0, None
        )
        push = (strength[..., None] * normalize(away)).sum(axis=2)  # (envs, evaders, 2)

        desired = normalize(pull + push) * config.evader_max_speed
        return velocity_command(state.evader_velocities, desired, config.evader_max_acceleration, config.time_step)


EVADER_POLICIES: dict[str, type[Evader]] = {
    "goal_seeker": GoalSeeker,
    "potential_field": PotentialFieldEvader,
}


def make_evader_policy(name: str, **arguments) -> Evader:
    try:
        return EVADER_POLICIES[name](**arguments)
    except KeyError:
        raise ValueError(f"unknown evader policy {name!r}; options: {list(EVADER_POLICIES)}") from None
