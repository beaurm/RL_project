# Scripts

Setup once:
```bash
uv venv && uv pip install -e ".[dev]"
source .venv/bin/activate
```

## Agents (pursuers)
An agent controls the pursuer team. Every agent is a `.py` file in `agents/` that defines `make_agent(config)`. Pass just the filename (`pure_pursuit.py`); other paths work too.

| file | behaviour |
|---|---|
| `idle.py` | does nothing |
| `pure_pursuit.py` | each pursuer chases its nearest evader |
| `lead_intercept.py` | aims where the nearest evader will be |
| `goal_guard.py` | forms an arc around the goal facing the closest threat |
| `random_agent.py` | random actions (minimal template) |

To add an agent, drop a new file in `agents/`.

## Evaders
Evaders are always scripted. `--evader` picks their behaviour:
- `goal_seeker` (default): flies straight at the goal, ignores pursuers
- `potential_field`: heads for the goal but swerves away from pursuers within 2 units

## watch.py
Animate agents side by side, one panel per agent, all on the same episode (same seed, same start positions).
```bash
python scripts/watch.py                                      # pure_pursuit.py alone
python scripts/watch.py pure_pursuit.py goal_guard.py        # 2 panels, compare them
python scripts/watch.py goal_guard.py --evader potential_field --seed 3
python scripts/watch.py pure_pursuit.py --save episode.gif   # save instead of showing
```
Blue = pursuers (dashed = capture radius), red = evader, grey = captured, gold = scored, green = goal.

## run_baselines.py
Evaluate agents over many episodes against each evader policy, with no graphics. With no arguments it runs every file in `agents/`.
```bash
python scripts/run_baselines.py
python scripts/run_baselines.py pure_pursuit.py goal_guard.py --episodes 1000
```
Columns: `return` (+1 per capture, −1 per goal), `captured` / `scored` (fraction of evaders), `length` (steps). Each is shown as mean ± 95% CI.

## Common flags
| flag | meaning |
|---|---|
| `--speed-ratio` | evader max speed / pursuer max speed |
| `--n-pursuers`, `--n-evaders` | team sizes |
| `--seed` | random seed (same seed = same episodes) |
| `--evader` | evader behaviour, see above (watch.py only; run_baselines runs both) |

Use `-h` on any script for the full list.
