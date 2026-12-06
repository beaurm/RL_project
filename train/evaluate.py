"""Episode-based evaluation for the trained PPO policy."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Callable

import numpy as np
from stable_baselines3 import PPO

from pursuit_env import EnvConfig, PursuitGymEnv


ActionFunction = Callable[[np.ndarray, PursuitGymEnv], np.ndarray]


def evaluate(
    config: EnvConfig,
    episodes: int,
    seed: int,
    action: ActionFunction,
    evader_speed_ratio: float | None = None,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    if episodes < 1:
        raise ValueError("episodes must be at least 1.")
    env = PursuitGymEnv(config)
    if evader_speed_ratio is not None:
        env.set_evader_speed_ratio(evader_speed_ratio)
    records = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            total_reward = 0.0
            length = 0
            terminated = truncated = False
            while not (terminated or truncated):
                observation, reward, terminated, truncated, info = env.step(action(observation, env))
                total_reward += reward
                length += 1
            records.append(
                {
                    "capture_success": float(info["capture_success"]),
                    "goal_defended": float(info["scored_count"] == 0),
                    "evader_score_success": float(info["evader_score_success"]),
                    "captured_fraction": info["captured_count"] / config.n_evaders,
                    "scored_fraction": info["scored_count"] / config.n_evaders,
                    "timeout": float(truncated),
                    "episode_return": total_reward,
                    "episode_length": float(length),
                }
            )
    finally:
        env.close()

    summary = {key: float(np.mean([row[key] for row in records])) for key in records[0]}
    success = summary["capture_success"]
    z = 1.96
    denominator = 1 + z * z / episodes
    center = (success + z * z / (2 * episodes)) / denominator
    margin = z * math.sqrt(success * (1 - success) / episodes + z * z / (4 * episodes**2)) / denominator
    summary["capture_success_ci_low"] = max(0.0, center - margin)
    summary["capture_success_ci_high"] = min(1.0, center + margin)
    return summary, records


def evaluate_model(
    model: PPO,
    config: EnvConfig,
    episodes: int,
    seed: int,
    evader_speed_ratio: float | None = None,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    def action(observation: np.ndarray, _: PursuitGymEnv) -> np.ndarray:
        return model.predict(observation, deterministic=True)[0]

    return evaluate(config, episodes, seed, action, evader_speed_ratio)


def evaluate_agent(
    agent,
    config: EnvConfig,
    episodes: int,
    seed: int,
    evader_speed_ratio: float | None = None,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    agent.reset(1, seed=seed)

    def action(_: np.ndarray, env: PursuitGymEnv) -> np.ndarray:
        return agent.act(env.simulator.state)[0]

    return evaluate(config, episodes, seed, action, evader_speed_ratio)


def save_results(path: str | Path, metrics: dict[str, float]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics))
        writer.writeheader()
        writer.writerow(metrics)
