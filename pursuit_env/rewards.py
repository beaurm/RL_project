"""Shared capture and score rewards."""

from __future__ import annotations

import numpy as np

from .config import EnvConfig


def team_reward(
    newly_captured: np.ndarray,
    newly_scored: np.ndarray,
    config: EnvConfig,
    safe_step: np.ndarray,
    all_captured: np.ndarray,
    timed_out: np.ndarray,
) -> np.ndarray:
    reward = config.reward_capture * newly_captured
    reward += config.reward_goal * (newly_scored > 0)
    reward += config.reward_safe_step * safe_step
    reward += config.reward_all_captured * all_captured
    reward += config.reward_timeout * timed_out
    return reward
