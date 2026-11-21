"""Each pursuer flies at max speed toward the current position of its nearest evader.

Scripted: reads the exact world state rather than the observation.
"""

import numpy as np

from pursuit_env import EnvConfig
from pursuit_env.agents import Agent
from pursuit_env.physics import normalize
from pursuit_env.steering import nearest_active_evader, select_by_index, velocity_command


class PurePursuit(Agent):
    def __init__(self, config: EnvConfig):
        self.config = config

    def act(self, observation, state):
        config = self.config
        target_index, has_target = nearest_active_evader(
            state.pursuer_positions, state.evader_positions, state.evader_active
        )
        target = select_by_index(state.evader_positions, target_index)
        target = np.where(has_target[..., None], target, state.goal_position[:, None, :])  # nobody left: go home
        desired_velocity = normalize(target - state.pursuer_positions) * config.pursuer_max_speed
        return velocity_command(
            state.pursuer_velocities, desired_velocity, config.pursuer_max_acceleration, config.time_step
        )


def make_agent(config: EnvConfig) -> Agent:
    return PurePursuit(config)
