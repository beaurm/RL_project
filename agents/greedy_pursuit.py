"""Greedy direct pursuit: each pursuer chases its assigned evader at max speed."""

from __future__ import annotations

import numpy as np

from pursuit_env import EnvConfig
from pursuit_env.agents import Agent
from pursuit_env.physics import normalize
from pursuit_env.steering import assign_evaders, select_by_index, velocity_command


class GreedyPursuit(Agent):
    def __init__(self, config: EnvConfig):
        self.config = config

    def act(self, state) -> np.ndarray:
        config = self.config
        target_index, has_target = assign_evaders(
            state.pursuer_positions, state.evader_positions, state.evader_active
        )
        targets = select_by_index(state.evader_positions, target_index)
        desired = normalize(targets - state.pursuer_positions) * config.pursuer_max_speed
        desired = np.where(has_target[..., None], desired, 0.0)
        return velocity_command(state.pursuer_velocities, desired, config.pursuer_max_acceleration, config.time_step)


def make_agent(config: EnvConfig) -> Agent:
    return GreedyPursuit(config)
