"""Team reward.

Kept in its own module so optional shaping terms (e.g. getting closer to the
nearest evader) can be added later without touching the simulator. The
sparse capture / goal reward stays the official metric.
"""

from __future__ import annotations

import numpy as np

from .config import EnvConfig


def team_reward(newly_captured: np.ndarray, newly_scored: np.ndarray, config: EnvConfig) -> np.ndarray:
    """(envs,) reward shared by every pursuer for the current control step."""
    return config.reward_capture * newly_captured + config.reward_goal * newly_scored
