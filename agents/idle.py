"""Pursuers do nothing. Lower-bound sanity check."""

import numpy as np

from pursuit_env import EnvConfig
from pursuit_env.agents import Agent


class Idle(Agent):
    def act(self, observation, state):
        return np.zeros_like(state.pursuer_positions)


def make_agent(config: EnvConfig) -> Agent:
    return Idle()
