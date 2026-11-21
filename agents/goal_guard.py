"""Zone defense: form an arc around the goal, facing the most threatening evader.

The threat is the active evader closest to the goal. Pursuers spread over
angles [-spread, +spread] (radians) around the goal->threat direction, at
min(guard_radius, threat's distance to goal) from the goal, slowing down as
they reach their spot. Pursuer k always takes spot k.

Scripted: reads the exact world state rather than the observation.
"""

import numpy as np

from pursuit_env import EnvConfig
from pursuit_env.agents import Agent
from pursuit_env.physics import length, normalize
from pursuit_env.steering import velocity_command


class GoalGuard(Agent):
    def __init__(self, config: EnvConfig, guard_radius: float = 1.5, spread: float = 0.6, arrive_gain: float = 2.0):
        self.config = config
        self.guard_radius = guard_radius
        self.spread = spread
        self.arrive_gain = arrive_gain  # how quickly pursuers slow down near their spot

    def act(self, observation, state):
        config = self.config
        n_envs, n_pursuers, _ = state.pursuer_positions.shape
        goal_to_evader = state.evader_positions - state.goal_position[:, None, :]  # (envs, evaders, 2)
        distance_to_goal = np.where(state.evader_active, length(goal_to_evader), np.inf)
        threat = distance_to_goal.argmin(axis=1)  # (envs,)
        has_threat = np.isfinite(distance_to_goal.min(axis=1))

        threat_direction = goal_to_evader[np.arange(n_envs), threat]  # (envs, 2)
        base_angle = np.arctan2(threat_direction[:, 1], threat_direction[:, 0])
        angle_offsets = np.linspace(-self.spread, self.spread, n_pursuers) if n_pursuers > 1 else np.zeros(1)
        angles = base_angle[:, None] + angle_offsets[None, :]  # (envs, pursuers)
        radius = np.minimum(self.guard_radius, length(threat_direction))[:, None]
        spots = state.goal_position[:, None, :] + radius[..., None] * np.stack(
            [np.cos(angles), np.sin(angles)], axis=-1
        )
        spots = np.where(has_threat[:, None, None], spots, state.pursuer_positions)  # nobody left: stay put

        to_spot = spots - state.pursuer_positions
        speed = np.minimum(config.pursuer_max_speed, self.arrive_gain * length(to_spot))
        desired_velocity = normalize(to_spot) * speed[..., None]
        return velocity_command(
            state.pursuer_velocities, desired_velocity, config.pursuer_max_acceleration, config.time_step
        )


def make_agent(config: EnvConfig) -> Agent:
    return GoalGuard(config)
