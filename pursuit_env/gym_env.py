"""Gymnasium interface for the pursuit-evasion simulator."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import EnvConfig
from .core import PursuitEvasionSimulator
from .observations import global_observation, global_observation_bounds
from .state import Status


class PursuitGymEnv(gym.Env):
    """One episode of the simulator, with all pursuers controlled by the action."""

    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | None = None):
        super().__init__()
        self.config = config or EnvConfig()
        self.simulator = PursuitEvasionSimulator(self.config, n_envs=1)
        low, high = global_observation_bounds(self.config)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.config.n_pursuers, 2),
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.simulator.reset(seed)
        return self._observation(), {}

    def set_evader_speed_ratio(self, speed_ratio: float) -> None:
        self.simulator.set_evader_speed_ratio(speed_ratio)

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32)
        reward, terminated, truncated, details = self.simulator.step(action[None, ...])
        state = self.simulator.state
        captured = int(np.count_nonzero(state.evader_status[0] == Status.CAPTURED))
        scored = int(np.count_nonzero(state.evader_status[0] == Status.SCORED))
        info = {
            "captured": int(details["captured"][0]),
            "scored": int(details["scored"][0]),
            "captured_count": captured,
            "scored_count": scored,
            "capture_success": captured == self.config.n_evaders and scored == 0,
            "evader_score_success": scored > 0,
        }
        return (
            self._observation(),
            float(reward[0]),
            bool(terminated[0]),
            bool(truncated[0]),
            info,
        )

    def _observation(self) -> np.ndarray:
        return global_observation(self.simulator.state, self.config)[0]
