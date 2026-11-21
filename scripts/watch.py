"""Watch one or more pursuer agents, side by side, from the same starting positions.

Agents are files in ``agents/`` (``*.py`` defining ``make_agent(config)``).

    python scripts/watch.py random_agent.py
    python scripts/watch.py pure_pursuit.py goal_guard.py --seed 3
    python scripts/watch.py goal_guard.py --evader potential_field --save episode.gif
"""

from __future__ import annotations

import argparse

from pursuit_env import EVADER_POLICIES, EnvConfig
from pursuit_env.agents import agent_display_name, load_agent
from pursuit_env.render import animate, record_episode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("agents", nargs="*", default=["pure_pursuit.py"], help="agent files (looked up in agents/)")
    parser.add_argument("--evader", default="goal_seeker", choices=list(EVADER_POLICIES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed-ratio", type=float, default=EnvConfig.speed_ratio)
    parser.add_argument("--n-pursuers", type=int, default=EnvConfig.n_pursuers)
    parser.add_argument("--n-evaders", type=int, default=EnvConfig.n_evaders)
    parser.add_argument("--fps", type=int, default=20, help="animation frames per second")
    parser.add_argument("--save", default=None, help="output path (.gif or .mp4); omit to open a window")
    arguments = parser.parse_args()

    config = EnvConfig(
        speed_ratio=arguments.speed_ratio,
        n_pursuers=arguments.n_pursuers,
        n_evaders=arguments.n_evaders,
        evader_policy=arguments.evader,
    )

    runs = []
    for agent_file in arguments.agents:
        frames = record_episode(config, load_agent(agent_file, config), seed=arguments.seed)
        name = agent_display_name(agent_file)
        last = frames[-1]
        print(f"{name:<20} steps={last['step_count']:>4}  final status={last['evader_status'].tolist()}")
        runs.append((name, frames))
    animate(runs, config, save_path=arguments.save, frames_per_second=arguments.fps)


if __name__ == "__main__":
    main()
