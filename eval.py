"""Evaluate a saved model, optionally against a different evader policy or episode length.

    uv run python eval.py --run runs/sha_mappo_gs_50m
    uv run python eval.py --run runs/sha_mappo_gs_50m --evader potential_field --episodes 1000
    uv run python eval.py --run runs/sha_mappo_gs_50m --watch 1 2 3   # open a window, no metrics

    # Several episode lengths:
    uv run python eval.py --run runs/sha_mappo_pf_ppo_goalonly_minstd_40steps_50m --max-steps 40 70 300
    # Save GIFs of seeds 1-3 (one file per episode length) in <run>/gifs/eval/:
    uv run python eval.py --run runs/sha_mappo_pf_ppo_goalonly_minstd_40steps_50m --max-steps 40 300 --gif 1 2 3
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from config import load_config
from model.mappo import MAPPO
from pursuit_env import EnvConfig
from pursuit_env.agents import agent_display_name, list_agent_files, load_agent
from train.evaluate import evaluate_agent, evaluate_model

# Default arguments for each evader policy, matching the configs.
EVADER_ARGUMENTS = {
    "goal_seeker": {},
    "potential_field": {"goal_weight": 1.0, "repel_weight": 1.0, "repel_radius": 2.0},
}


def table_row(name: str, max_steps: int, metrics: dict[str, float]) -> str:
    return (
        f"{name:28s} {max_steps:9d} {metrics['goal_defended'] * 100:8.1f}% {metrics['timeout'] * 100:7.1f}%"
        f" {metrics['capture_success'] * 100:8.1f}% {metrics['episode_length']:7.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Run folder, e.g. runs/sha_mappo_gs_50m")
    parser.add_argument("--agent", nargs="+", default=None, help="Scripted agent name(s) in agents/, or 'all'")
    parser.add_argument("--checkpoint", default="best_model", help="best_model or final_model")
    parser.add_argument("--episodes", type=int, default=None, help="Default: evaluation.episodes from the run's config")
    parser.add_argument("--seed", type=int, default=None, help="Default: evaluation.seed from the run's config")
    parser.add_argument("--evader", choices=sorted(EVADER_ARGUMENTS), default=None, help="Override the evader policy")
    parser.add_argument("--speed-ratio", type=float, default=None, help="Override environment.speed_ratio")
    parser.add_argument("--max-steps", type=int, nargs="+", default=None, metavar="N",
                        help="Evaluate with these episode lengths (default: the run's max_steps)")
    parser.add_argument("--gif", type=int, nargs="+", metavar="SEED",
                        help="Only save a GIF of these seeds side by side for each episode length, in <run>/gifs/eval/")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--watch", type=int, nargs="+", metavar="SEED",
                        help="Show these episodes side by side in a window instead of computing metrics")
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()

    run = Path(args.run)
    config = load_config(run / "config.yaml")
    environment = dict(config["environment"])
    if args.evader and args.evader != environment["evader_policy"]:
        environment["evader_policy"] = args.evader
        environment["evader_policy_arguments"] = EVADER_ARGUMENTS[args.evader]
    if args.speed_ratio is not None:
        environment["speed_ratio"] = args.speed_ratio
    episodes = args.episodes or int(config["evaluation"]["episodes"])
    seed = args.seed if args.seed is not None else int(config["evaluation"]["seed"])
    base_config = EnvConfig(**environment)
    lengths = args.max_steps or [base_config.max_steps]
    agent_names = (
        [agent_display_name(f) for f in list_agent_files()]
        if args.agent and "all" in args.agent
        else (args.agent or [])
    )

    model = MAPPO.load(run / args.checkpoint, device=args.device)
    from model.agent import PPOAgent

    if args.watch:
        from pursuit_env.render import animate, record_episode

        env_config = replace(base_config, max_steps=lengths[0])
        controller = load_agent(agent_names[0], env_config) if agent_names else PPOAgent(model, env_config)
        episodes_frames = [
            (f"seed {seed}", record_episode(env_config, controller, seed)) for seed in args.watch
        ]
        animate(episodes_frames, env_config, frames_per_second=args.fps)
        return

    if args.gif:
        import matplotlib

        matplotlib.use("Agg")
        from pursuit_env.render import animate, record_episode

        output = run / "gifs" / "eval"
        output.mkdir(parents=True, exist_ok=True)
        for max_steps in lengths:
            env_config = replace(base_config, max_steps=max_steps)
            label = agent_names[0] if agent_names else args.checkpoint
            controller = load_agent(agent_names[0], env_config) if agent_names else PPOAgent(model, env_config)
            seeds = "-".join(str(seed) for seed in args.gif)
            path = output / f"{label}_{env_config.evader_policy}_{max_steps}steps_seeds_{seeds}.gif"
            frames = [
                (f"seed {gif_seed}, max {max_steps} steps", record_episode(env_config, controller, gif_seed))
                for gif_seed in args.gif
            ]
            animate(frames, env_config, save_path=str(path), frames_per_second=args.fps)
            print(f"saved {path}")
        return

    print(f"{run.name}/{args.checkpoint} vs {base_config.evader_policy}, {episodes} episodes per row"
          f" (trained with max_steps={base_config.max_steps})")
    if len(lengths) == 1 and not agent_names:
        metrics, _ = evaluate_model(model, replace(base_config, max_steps=lengths[0]), episodes, seed)
        print(json.dumps(metrics, indent=2))
        return

    print(f"{'pursuers':28s} {'max_steps':>9s} {'defended':>9s} {'timeout':>8s} {'captures':>9s} {'length':>7s}")
    for max_steps in lengths:
        env_config = replace(base_config, max_steps=max_steps)
        metrics, _ = evaluate_model(model, env_config, episodes, seed)
        print(table_row(f"RL ({args.checkpoint})", max_steps, metrics), flush=True)
        for name in agent_names:
            metrics, _ = evaluate_agent(load_agent(name, env_config), env_config, episodes, seed)
            print(table_row(name, max_steps, metrics), flush=True)


if __name__ == "__main__":
    main()
