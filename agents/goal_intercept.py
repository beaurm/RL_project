"""Goal-interception pursuers: intercept each assigned evader along its line to the goal."""

from __future__ import annotations

import numpy as np

from pursuit_env import EnvConfig
from pursuit_env.agents import Agent
from pursuit_env.physics import length, normalize
from pursuit_env.steering import assign_evaders, select_by_index, velocity_command


class GoalIntercept(Agent):
    def __init__(self, config: EnvConfig):
        self.config = config

    def act(self, state) -> np.ndarray:
        config = self.config
        target_index, has_target = assign_evaders(
            state.pursuer_positions, state.evader_positions, state.evader_active
        )
        evaders = select_by_index(state.evader_positions, target_index)
        goal = state.goal_position[:, None, :]

        # Lead the evader along the evader->goal segment proportionally to the speed ratio.
        to_evader = evaders - goal
        evader_goal_dist = length(to_evader)
        dist_to_evader = length(evaders - state.pursuer_positions)
        lead = dist_to_evader * (config.speed_ratio / (1.0 + config.speed_ratio))
        intercept_dist = np.clip(evader_goal_dist - lead, 0.0, evader_goal_dist)
        targets = goal + normalize(to_evader) * intercept_dist[..., None]

        desired = normalize(targets - state.pursuer_positions) * config.pursuer_max_speed
        desired = np.where(has_target[..., None], desired, 0.0)
        return velocity_command(state.pursuer_velocities, desired, config.pursuer_max_acceleration, config.time_step)


def make_agent(config: EnvConfig) -> Agent:
    return GoalIntercept(config)
