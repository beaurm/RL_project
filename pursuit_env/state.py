"""World state for a batch of environments simulated together.

Every array starts with an "envs" dimension: index i is environment i.
Shapes never change during an episode: captured / scored evaders stay in the
arrays, frozen in place, and are flagged through ``evader_status``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .config import EnvConfig


class Status(IntEnum):
    ACTIVE = 0
    CAPTURED = 1
    SCORED = 2


@dataclass
class WorldState:
    pursuer_positions: np.ndarray  # (envs, pursuers, 2)
    pursuer_velocities: np.ndarray  # (envs, pursuers, 2)
    evader_positions: np.ndarray  # (envs, evaders, 2)
    evader_velocities: np.ndarray  # (envs, evaders, 2)
    goal_position: np.ndarray  # (envs, 2)
    evader_status: np.ndarray  # (envs, evaders), values from Status
    step_count: np.ndarray  # (envs,), control steps elapsed in the episode

    @classmethod
    def zeros(cls, n_envs: int, config: EnvConfig) -> "WorldState":
        n_pursuers, n_evaders = config.n_pursuers, config.n_evaders
        return cls(
            pursuer_positions=np.zeros((n_envs, n_pursuers, 2)),
            pursuer_velocities=np.zeros((n_envs, n_pursuers, 2)),
            evader_positions=np.zeros((n_envs, n_evaders, 2)),
            evader_velocities=np.zeros((n_envs, n_evaders, 2)),
            goal_position=np.zeros((n_envs, 2)),
            evader_status=np.full((n_envs, n_evaders), Status.ACTIVE, dtype=np.int8),
            step_count=np.zeros(n_envs, dtype=np.int64),
        )

    @property
    def n_envs(self) -> int:
        return self.pursuer_positions.shape[0]

    @property
    def evader_active(self) -> np.ndarray:
        """(envs, evaders) bool: evaders still in play."""
        return self.evader_status == Status.ACTIVE

    def copy(self) -> "WorldState":
        return WorldState(**{name: array.copy() for name, array in self.__dict__.items()})
