# Pursuit PPO

The simulator follows Gymnasium's `reset()` and `step()` API. The trainer uses Stable-Baselines3's PPO rollout and optimizer machinery with MAPPO's clipped objective: one shared actor sees each pursuer's state first, the other agents, and the global evader and goal state; a centralized critic sees the global state. The clipped likelihood ratio is computed separately for each pursuer and averaged, using the team's shared advantage. Set `training.policy.target_assignment` in YAML to include or omit the nearest-evader one-hot cue in actor observations.

```python
import gymnasium as gym
from pursuit_env import EnvConfig

env = gym.make("PursuitEvasion-v0", config=EnvConfig())
observation, info = env.reset(seed=0)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Each YAML file defines one experiment, including its evader policy and PPO settings. Training, validation, final evaluation, TensorBoard logs, checkpoints, and GIFs are written under `runs/<experiment_name>/`.

An evader reaching the goal ends the episode. The pursuers get `+0.01` for each safe step, `-10` for a goal score, and `+1` if the time limit is reached without a score. Capturing an evader is worth `+1`, with another `+4` for capturing the whole team. These weights are in each config's `environment` section. Evaluation reports both full-team captures and whether the goal was defended.

```sh
uv run python main.py --config config/goal_seeker.yaml
uv run python main.py --config config/potential_field.yaml
uv run tensorboard --logdir runs
```
