"""Negative of the paper's shared evader-team event reward, plus an optional survival bonus."""

from __future__ import annotations

import numpy as np

from .config import EnvConfig


def team_reward(
    newly_captured: np.ndarray,
    newly_scored: np.ndarray,
    evader_collisions: np.ndarray,
    evader_boundary_hits: np.ndarray,
    pursuer_collisions: np.ndarray,
    survived_steps: np.ndarray,
    config: EnvConfig,
) -> np.ndarray:
    reward = -config.reward_evader_success * newly_scored
    reward += config.reward_evader_collision * evader_collisions
    reward += config.reward_capture * newly_captured
    reward += config.reward_evader_boundary * evader_boundary_hits
    reward -= config.reward_pursuer_collision * pursuer_collisions
    reward += config.reward_survival * survived_steps
    return reward / (config.n_evaders * config.n_pursuers)

