"""Evaluate a saved model, or a scripted pursuer.

    uv run python eval.py --run runs/experiments/s67_taF_eGS_rc0_pcp0
    uv run python eval.py --run runs/experiments/s67_taF_eGS_rc0_pcp0 --episodes 1000
    uv run python eval.py --run runs/experiments/s67_taF_eGS_rc0_pcp0 --seed 1
    uv run python eval.py --run runs/experiments/s67_taF_eGS_rc0_pcp0 --evader potential_field
    uv run python eval.py --run runs/experiments/s67_taF_eGS_rc0_pcp0 --agent goal_intercept
"""

import argparse
import json
from pathlib import Path

from config import load_config
from model.mappo import MAPPO
from pursuit_env import EnvConfig
from pursuit_env.agents import load_agent
from train.evaluate import evaluate_agent, evaluate_model

EVADER_ARGUMENTS = {
    "goal_seeker": {},
    "potential_field": {"goal_weight": 1.0, "repel_weight": 1.0, "repel_radius": 2.0},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Run folder, e.g. runs/experiments/s67_taF_eGS_rc0_pcp0")
    parser.add_argument("--checkpoint", default="best_model", help="best_model or final_model")
    parser.add_argument("--episodes", type=int, default=None, help="Default: evaluation.episodes from the run's config")
    parser.add_argument("--seed", type=int, default=None, help="Default: evaluation.seed from the run's config")
    parser.add_argument("--agent", default=None, help="Scripted pursuer in agents/ ")
    parser.add_argument("--evader", choices=sorted(EVADER_ARGUMENTS), default=None, help="Override the evader policy")
    args = parser.parse_args()

    run = Path(args.run)
    config = load_config(run / "config.yaml")
    environment = dict(config["environment"])
    if args.evader and args.evader != environment["evader_policy"]:
        environment["evader_policy"] = args.evader
        environment["evader_policy_arguments"] = EVADER_ARGUMENTS[args.evader]
    env_config = EnvConfig(**environment)
    episodes = args.episodes or int(config["evaluation"]["episodes"])
    seed = args.seed if args.seed is not None else int(config["evaluation"]["seed"])

    if args.agent:
        metrics, _ = evaluate_agent(load_agent(args.agent, env_config), env_config, episodes, seed)
    else:
        model = MAPPO.load(run / args.checkpoint, device="cpu")
        metrics, _ = evaluate_model(model, env_config, episodes, seed)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
