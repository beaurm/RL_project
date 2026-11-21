"""Evaluate pursuer agents against every scripted evader policy.

Agents are files in ``agents/`` (``*.py`` defining ``make_agent(config)``); by
default every file there is evaluated. Prints per-episode averages with 95%
confidence intervals (normal approximation).

    python scripts/run_baselines.py --episodes 1000 --speed-ratio 1.5
    python scripts/run_baselines.py pure_pursuit.py goal_guard.py
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np

from pursuit_env import EVADER_POLICIES, EnvConfig, PursuitEvasionSimulator, Status
from pursuit_env.agents import Agent, agent_display_name, list_agent_files, load_agent


def mean_with_confidence_interval(values: np.ndarray) -> str:
    mean = values.mean()
    half_width = 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")
    return f"{mean:6.3f} ± {half_width:5.3f}"


def evaluate(config: EnvConfig, agent: Agent, n_episodes: int, seed: int) -> dict[str, np.ndarray | float]:
    """Play n_episodes at once (one per environment in the batch) until all have ended."""
    simulator = PursuitEvasionSimulator(config, n_envs=n_episodes, seed=seed)
    observation = simulator.reset()
    agent.reset(n_episodes, seed + 1)
    episode_return = np.zeros(n_episodes)
    n_steps = 0
    start_time = time.perf_counter()
    while not simulator.finished.all():
        observation, reward, _, _, _ = simulator.step(agent.act(observation, simulator.state))
        episode_return += reward
        n_steps += 1
    elapsed = time.perf_counter() - start_time
    status = simulator.state.evader_status
    return {
        "return": episode_return,
        "captured_fraction": (status == Status.CAPTURED).mean(axis=1),
        "scored_fraction": (status == Status.SCORED).mean(axis=1),
        "length": simulator.state.step_count.astype(float),
        "env_steps_per_second": n_steps * n_episodes / elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "agents", nargs="*", default=list_agent_files(), help="agent files (default: every file in agents/)"
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed-ratio", type=float, default=EnvConfig.speed_ratio)
    parser.add_argument("--n-pursuers", type=int, default=EnvConfig.n_pursuers)
    parser.add_argument("--n-evaders", type=int, default=EnvConfig.n_evaders)
    arguments = parser.parse_args()

    base_config = EnvConfig(
        speed_ratio=arguments.speed_ratio, n_pursuers=arguments.n_pursuers, n_evaders=arguments.n_evaders
    )
    print(
        f"pursuers={base_config.n_pursuers} evaders={base_config.n_evaders} speed_ratio={base_config.speed_ratio} "
        f"episodes={arguments.episodes} seed={arguments.seed}\n"
    )
    header = f"{'evader':<16}{'agent':<22}{'return':>16}{'captured':>16}{'scored':>16}{'length':>18}{'steps/s':>12}"
    print(header)
    print("-" * len(header))
    for evader in EVADER_POLICIES:
        config = replace(base_config, evader_policy=evader)
        for agent_file in arguments.agents:
            results = evaluate(config, load_agent(agent_file, config), arguments.episodes, arguments.seed)
            print(
                f"{evader:<16}{agent_display_name(agent_file):<22}"
                f"{mean_with_confidence_interval(results['return']):>16}"
                f"{mean_with_confidence_interval(results['captured_fraction']):>16}"
                f"{mean_with_confidence_interval(results['scored_fraction']):>16}"
                f"{mean_with_confidence_interval(results['length']):>18}"
                f"{results['env_steps_per_second']:>12.0f}"
            )
        print()


if __name__ == "__main__":
    main()
