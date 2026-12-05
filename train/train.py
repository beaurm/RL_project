"""Train and evaluate a shared-policy pursuer team from a YAML config."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from model.agent import PPOAgent
from model.mappo import MAPPO, MAPPOBuffer
from model.policy import MAPPOPolicy
from pursuit_env import EnvConfig
from pursuit_env.render import animate, record_episode
from .evaluate import evaluate_model, save_results
from .vector_env import BatchedPursuitVecEnv

EVALUATION_METRICS = (
    "capture_success",
    "capture_success_ci_low",
    "capture_success_ci_high",
    "goal_defended",
    "evader_score_success",
    "captured_fraction",
    "scored_fraction",
    "timeout",
    "episode_return",
    "episode_length",
)
TENSORBOARD_METRIC_NAMES = {
    "capture_success": "capture",
    "capture_success_ci_low": "cap_ci_lo",
    "capture_success_ci_high": "cap_ci_hi",
    "goal_defended": "defended",
    "evader_score_success": "score",
    "captured_fraction": "captured",
    "scored_fraction": "scored",
    "timeout": "timeout",
    "episode_return": "return",
    "episode_length": "length",
}


class EvaluationCallback(BaseCallback):
    def __init__(self, config: EnvConfig, settings: dict[str, Any], run_dir: Path):
        super().__init__()
        self.config = config
        self.frequency = int(settings["frequency"])
        self.episodes = int(settings["validation_episodes"])
        self.seed = int(settings["validation_seed"])
        self.run_dir = run_dir
        self.best_reward = float("-inf")
        self.next_evaluation = self.frequency
        self.csv_path = run_dir / "evaluation" / "validation.csv"
        self.best_path = run_dir / "best_model"

    def _on_training_start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(["timesteps", *EVALUATION_METRICS])

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_evaluation:
            return True

        metrics, _ = evaluate_model(self.model, self.config, self.episodes, self.seed)
        for name, value in metrics.items():
            self.logger.record(f"evaluation/{name}", value)
        with self.csv_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow([self.num_timesteps, *(metrics[name] for name in EVALUATION_METRICS)])
        reward = metrics["episode_return"]
        if reward > self.best_reward:
            self.best_reward = reward
            self.model.save(self.best_path)
        self.next_evaluation += self.frequency
        return True


def _make_gifs(model: PPO, config: EnvConfig, settings: dict[str, Any], run_dir: Path) -> None:
    if not settings.get("make_gifs", True):
        return
    output = run_dir / "gifs"
    output.mkdir(parents=True, exist_ok=True)
    seeds = settings.get("seeds", [settings.get("seed", 7)])
    for seed in seeds:
        seed = int(seed)
        frames = record_episode(config, PPOAgent(model, config), seed)
        animate(
            [("ppo", frames)],
            config,
            save_path=str(output / f"ppo_seed_{seed}.gif"),
            frames_per_second=int(settings.get("fps", 20)),
            trail_length=int(settings.get("trail_length", 40)),
        )


def train_model(config: dict[str, Any]) -> PPO:
    environment = EnvConfig(**config["environment"])
    training = config["training"]
    evaluation = config["evaluation"]
    experiment = config["experiment_name"]
    root = Path(config.get("output", {}).get("runs_dir", "runs"))
    run_dir = root / experiment
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "tensorboard").mkdir(exist_ok=True)
    (run_dir / "evaluation").mkdir(exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    seed = int(training.get("seed", 0))
    torch.manual_seed(seed)
    n_envs = int(training.get("n_envs", 8))
    vector_env = BatchedPursuitVecEnv(environment, n_envs)
    policy_settings = training.get("policy", {})
    activation = getattr(torch.nn, policy_settings.get("activation", "Tanh"), None)
    if activation is None or not isinstance(activation, type) or not issubclass(activation, torch.nn.Module):
        raise ValueError("training.policy.activation must name a torch.nn activation, such as Tanh or ReLU.")
    policy_kwargs = {
        "n_evaders": environment.n_evaders,
        "actor_hidden_sizes": policy_settings.get("actor_hidden_sizes", [128, 128]),
        "critic_hidden_sizes": policy_settings.get("critic_hidden_sizes", [128, 128]),
        "target_assignment": bool(policy_settings.get("target_assignment", True)),
        "activation_fn": activation,
        "log_std_init": float(policy_settings.get("log_std_init", -0.5)),
        "ortho_init": False,
    }
    ppo_settings = training.get("ppo", {})
    device = training.get("device", "cpu")
    model = MAPPO(
        MAPPOPolicy,
        vector_env,
        rollout_buffer_class=MAPPOBuffer,
        rollout_buffer_kwargs={"n_agents": environment.n_pursuers},
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(run_dir / "tensorboard"),
        seed=seed,
        device=device,
        verbose=int(training.get("verbose", 1)),
        **ppo_settings,
    )
    callback = EvaluationCallback(environment, evaluation, run_dir)
    model.learn(
        total_timesteps=int(training["total_timesteps"]),
        callback=callback,
        tb_log_name=experiment,
        progress_bar=bool(training.get("progress_bar", False)),
    )
    model.save(run_dir / "final_model")

    training_model = model
    if callback.best_path.with_suffix(".zip").exists():
        model = MAPPO.load(callback.best_path, env=vector_env, device=training.get("device", "cpu"))
    metrics, _ = evaluate_model(
        model,
        environment,
        int(evaluation["episodes"]),
        int(evaluation["seed"]),
    )
    save_results(run_dir / "evaluation" / "final.csv", metrics)
    (run_dir / "evaluation" / "final.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    for metric, value in metrics.items():
        short_name = TENSORBOARD_METRIC_NAMES.get(metric, metric)
        training_model.logger.record(f"final/ppo/{short_name}", value)
    training_model.logger.dump(training_model.num_timesteps)
    _make_gifs(training_model, environment, config.get("rendering", {}), run_dir)
    vector_env.close()
    return model
