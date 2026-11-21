"""Random pursuers: uniform actions in [-1, 1] every step.

Minimal template for an agent file: define an Agent subclass and a
``make_agent(config)`` function that returns it.
"""

import numpy as np

from pursuit_env import EnvConfig
from pursuit_env.agents import Agent


class RandomAgent(Agent):
    def __init__(self, config: EnvConfig):
        self.config = config
        self.random_generator = np.random.default_rng()

    def reset(self, n_envs, seed=None):
        self.random_generator = np.random.default_rng(seed)

    def act(self, observation, state):
        n_envs, n_pursuers, _ = observation["local"].shape
        return self.random_generator.uniform(-1.0, 1.0, size=(n_envs, n_pursuers, 2))


def make_agent(config: EnvConfig) -> Agent:
    return RandomAgent(config)
