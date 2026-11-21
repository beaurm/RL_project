"""Each pursuer flies toward where its nearest evader WILL be, not where it is now.

Prediction: assume the evader keeps its current velocity for ``lead_time``
seconds, where lead_time = (distance to evader) / (pursuer max speed), i.e.
roughly how long the pursuer needs to get there. Capped at ``max_lead_time``.

Scripted: reads the exact world state rather than the observation.
"""

import numpy as np

from pursuit_env import EnvConfig
from pursuit_env.agents import Agent
from pursuit_env.physics import length, normalize
from pursuit_env.steering import nearest_active_evader, select_by_index, velocity_command


class LeadIntercept(Agent):
    def __init__(self, config: EnvConfig, max_lead_time: float = 3.0):
        self.config = config
        self.max_lead_time = max_lead_time

    def act(self, observation, state):
        config = self.config
        target_index, has_target = nearest_active_evader(
            state.pursuer_positions, state.evader_positions, state.evader_active
        )
        evader_position = select_by_index(state.evader_positions, target_index)
        evader_velocity = select_by_index(state.evader_velocities, target_index)

        distance = length(evader_position - state.pursuer_positions)
        lead_time = np.clip(distance / config.pursuer_max_speed, 0.0, self.max_lead_time)
        predicted_position = evader_position + evader_velocity * lead_time[..., None]

        target = np.where(has_target[..., None], predicted_position, state.goal_position[:, None, :])
        desired_velocity = normalize(target - state.pursuer_positions) * config.pursuer_max_speed
        return velocity_command(
            state.pursuer_velocities, desired_velocity, config.pursuer_max_acceleration, config.time_step
        )


def make_agent(config: EnvConfig) -> Agent:
    return LeadIntercept(config)
