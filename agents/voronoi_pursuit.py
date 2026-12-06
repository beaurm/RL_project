"""Voronoi-territory pursuit: partition space using a pursuer-only Voronoi diagram.

An active evader lies in pursuer P's Voronoi cell iff P is its nearest pursuer.
- 1 evader in cell: pursue that evader.
- 2+ evaders in cell (dual-coverage): move toward their centroid.
- 0 evaders in cell: move toward the nearest active evader to shift the Voronoi boundary.
"""

from __future__ import annotations

import numpy as np

from pursuit_env import EnvConfig
from pursuit_env.agents import Agent
from pursuit_env.physics import length, normalize
from pursuit_env.steering import nearest_active_evader, select_by_index, velocity_command


class VoronoiPursuit(Agent):
    def __init__(self, config: EnvConfig):
        self.config = config

    def act(self, state) -> np.ndarray:
        config = self.config
        n_envs, n_pursuers, _ = state.pursuer_positions.shape
        nearest_evader, has_target = nearest_active_evader(
            state.pursuer_positions, state.evader_positions, state.evader_active
        )
        fallback_targets = select_by_index(state.evader_positions, nearest_evader)

        # Pursuer-only Voronoi membership: each active evader belongs to its nearest pursuer.
        distances = length(state.pursuer_positions[:, :, None, :] - state.evader_positions[:, None, :, :])
        owner = distances.argmin(axis=1)  # (envs, evaders)

        targets = fallback_targets.copy()
        for env in range(n_envs):
            active = state.evader_active[env]
            for pursuer_index in range(n_pursuers):
                in_cell = active & (owner[env] == pursuer_index)
                if np.any(in_cell):
                    targets[env, pursuer_index] = state.evader_positions[env, in_cell].mean(axis=0)

        desired = normalize(targets - state.pursuer_positions) * config.pursuer_max_speed
        desired = np.where(has_target[..., None], desired, 0.0)
        return velocity_command(state.pursuer_velocities, desired, config.pursuer_max_acceleration, config.time_step)


def make_agent(config: EnvConfig) -> Agent:
    return VoronoiPursuit(config)
