"""Adapt a trained PPO model to the scripted-agent interface."""

from __future__ import annotations

import numpy as np
from stable_baselines3 import PPO

from pursuit_env import EnvConfig
from pursuit_env.agents import Agent
from pursuit_env.observations import global_observation
from pursuit_env.state import WorldState


class PPOAgent(Agent):
    def __init__(self, model: PPO, config: EnvConfig):
        self.model = model
        self.config = config

    def act(self, state: WorldState) -> np.ndarray:
        observation = global_observation(state, self.config)[0]
        actions, _ = self.model.predict(observation, deterministic=True)
        return np.asarray(actions, dtype=np.float32)[None, ...]
