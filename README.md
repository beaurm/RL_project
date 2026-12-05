# Pursuit PPO

The simulator follows Gymnasium's `reset()` and `step()` API. The trainer uses Stable-Baselines3's PPO rollout and optimizer machinery with MAPPO's clipped objective: one shared actor sees each pursuer's state first, the other agents, and the global evader and goal state; a centralized critic sees the global state. The clipped likelihood ratio is computed separately for each pursuer and averaged, using the team's shared advantage. Set `training.policy.target_assignment` in YAML to include or omit the nearest-evader one-hot cue in actor observations.

```python
import gymnasium as gym
from pursuit_env import EnvConfig

env = gym.make("PursuitEvasion-v0", config=EnvConfig())
observation, info = env.reset(seed=0)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Each YAML file defines one experiment, including its evader policy and PPO settings. Training, validation, final evaluation, TensorBoard logs, checkpoints, and GIFs are written under `runs/<experiment_name>/`. When GIF rendering is enabled, the trainer records the final PPO model once per seed in `rendering.seeds`; for example, `[7, 8, 9]` creates `ppo_seed_7.gif`, `ppo_seed_8.gif`, and `ppo_seed_9.gif`.

The shared pursuer reward is the negative of the paper's evader-team event reward, normalized by the number of pursuer-evader pairs: `(-Ks*success + Kee*evader_collision + Kc*capture + Kb*boundary - Kpp*pursuer_collision)/(Ne*Np)`. The configs use the paper's 4v4 coefficients for this 3v2 environment: goal success 30, evader collision 5, capture 30, evader boundary contact 5, and pursuer collision 20. This simulator maps success to its goal-radius event (the paper also requires low speed) and geofence collision to attempted wall crossing. Collision and boundary reward events count once per affected agent per episode; those contacts do not deactivate agents. Without an evader curriculum, best checkpoints are selected by mean validation episode return.

Potential-field evaders can optionally use a linear repel-weight curriculum. Add `training.evader_curriculum.repel_weight_start` to begin at that weight and ramp to `environment.evader_policy_arguments.repel_weight`; `ramp_timesteps` controls the ramp length and defaults to the full training duration. Configs without this block keep their fixed evader behavior. Because the opponent changes during a curriculum run, `best_model.zip` is an exact copy of the final checkpoint for those runs. The example config uses this option:

```sh
uv run python main.py --config config/sha_mappo_pf_curriculum_50m.yaml
```

To keep repel weight fixed while ramping evader speed, use `training.evader_speed_curriculum.speed_ratio_start`; it increases to `environment.speed_ratio`. See `config/sha_mappo_pf_speed_curriculum_50m.yaml` for an example.

```sh
uv run python main.py --config config/goal_seeker.yaml
uv run python main.py --config config/potential_field.yaml
uv run tensorboard --logdir runs
```
