"""SB3 vector interface backed by the simulator's batched NumPy state."""

from __future__ import annotations

import time

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from pursuit_env import EnvConfig, PursuitEvasionSimulator
from pursuit_env.observations import global_observation, global_observation_bounds
from pursuit_env.state import Status


class BatchedPursuitVecEnv(VecEnv):
    """Step many episodes in one vectorized simulator call."""

    def __init__(self, config: EnvConfig, n_envs: int):
        if n_envs < 1:
            raise ValueError("n_envs must be at least one.")
        self.config = config
        self.simulator = PursuitEvasionSimulator(config, n_envs=n_envs, autoreset=True)
        self._actions: np.ndarray | None = None
        self._episode_returns = np.zeros(n_envs, dtype=np.float64)
        self._episode_lengths = np.zeros(n_envs, dtype=np.int64)
        self._episode_started = np.full(n_envs, time.perf_counter())

        low, high = global_observation_bounds(config)
        observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(config.n_pursuers, 2),
            dtype=np.float32,
        )
        super().__init__(n_envs, observation_space, action_space)

    def reset(self) -> np.ndarray:
        seed = self._seeds[0]
        state = self.simulator.reset(seed=seed)
        self._reset_seeds()
        self._reset_options()
        self.reset_infos = [{} for _ in range(self.num_envs)]
        self._episode_returns.fill(0.0)
        self._episode_lengths.fill(0)
        self._episode_started.fill(time.perf_counter())
        return global_observation(state, self.config)

    def step_async(self, actions: np.ndarray) -> None:
        actions = np.asarray(actions, dtype=np.float32)
        expected = (self.num_envs, self.config.n_pursuers, 2)
        if actions.shape != expected:
            raise ValueError(f"actions must have shape {expected}, got {actions.shape}.")
        self._actions = actions

    def step_wait(self):
        if self._actions is None:
            raise RuntimeError("step_async() must be called before step_wait().")
        rewards, terminated, truncated, details = self.simulator.step(self._actions)
        self._actions = None
        dones = terminated | truncated
        terminal_state = details.get("final_state")
        terminal_observations = (
            global_observation(terminal_state, self.config) if terminal_state is not None else None
        )

        infos = []
        self._episode_returns += rewards
        self._episode_lengths += 1
        for index in range(self.num_envs):
            episode_state = terminal_state if dones[index] else self.simulator.state
            captured_count = int(np.count_nonzero(episode_state.evader_status[index] == Status.CAPTURED))
            scored_count = int(np.count_nonzero(episode_state.evader_status[index] == Status.SCORED))
            info = {
                "captured": int(details["captured"][index]),
                "scored": int(details["scored"][index]),
                "pursuer_contacts": int(details["pursuer_contacts"][index]),
                "captured_count": captured_count,
                "scored_count": scored_count,
                "capture_success": captured_count == self.config.n_evaders and scored_count == 0,
                "evader_score_success": scored_count > 0,
                # With a survival reward, a timeout is a real outcome: don't bootstrap past it.
                "TimeLimit.truncated": bool(
                    truncated[index] and not terminated[index] and self.config.reward_survival == 0
                ),
            }
            if dones[index]:
                info["terminal_observation"] = terminal_observations[index]
                info["episode"] = {
                    "r": float(self._episode_returns[index]),
                    "l": int(self._episode_lengths[index]),
                    "t": float(time.perf_counter() - self._episode_started[index]),
                }
                self._episode_returns[index] = 0.0
                self._episode_lengths[index] = 0
                self._episode_started[index] = time.perf_counter()
            infos.append(info)

        observations = global_observation(self.simulator.state, self.config)
        return observations, rewards.astype(np.float32), dones, infos

    def close(self) -> None:
        self._actions = None

    def set_evader_repel_weight(self, weight: float) -> None:
        if self.config.evader_policy != "potential_field":
            raise ValueError("repel_weight can only be set for a potential_field evader")
        self.simulator.evader_policy.repel_weight = float(weight)

    def set_evader_speed_ratio(self, speed_ratio: float) -> None:
        self.simulator.set_evader_speed_ratio(speed_ratio)

    def get_attr(self, attr_name: str, indices=None):
        selected = self._get_indices(indices)
        if attr_name == "render_mode":
            value = None
        elif hasattr(self, attr_name):
            value = getattr(self, attr_name)
        else:
            raise AttributeError(attr_name)
        return [value for _ in selected]

    def set_attr(self, attr_name: str, value, indices=None) -> None:
        if attr_name not in {"config"}:
            raise AttributeError(f"Cannot set {attr_name!r} on the batched environment.")
        self.config = value
        self.simulator.config = value
        self.simulator.set_evader_speed_ratio(value.speed_ratio)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs):
        raise AttributeError(f"The batched environment does not expose per-environment method {method_name!r}.")

    def env_is_wrapped(self, wrapper_class, indices=None) -> list[bool]:
        return [False for _ in self._get_indices(indices)]
