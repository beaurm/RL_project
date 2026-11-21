"""Pursuit-evasion simulator for a batch of environments.

Runs ``n_envs`` independent episodes side by side. The agent only controls
the pursuers; evaders are driven by a scripted policy owned by the simulator.

Step contract (every array starts with an "envs" dimension)::

    observation, reward, terminated, truncated, info = simulator.step(actions)

    actions                (envs, pursuers, 2)  values in [-1, 1]: acceleration as a fraction of the max
    observation["local"]   (envs, pursuers, local_observation_size)
    observation["global"]  (envs, global_observation_size)
    reward                 (envs,)  team reward for this step
    terminated             (envs,)  no evader left in play (a real ending: don't bootstrap the value)
    truncated              (envs,)  hit max_steps with evaders still in play (do bootstrap)

Without ``autoreset``, a finished environment stays frozen: further steps
leave it unchanged and give reward 0 until ``reset()``.
With ``autoreset=True``, finished environments restart at the end of the
step; the returned observation is from the new episode and the last
observation of the finished one is in ``info["final_observation"]``.

Each control step is split into ``physics_substeps`` physics updates, each doing:
    1. move pursuers and active evaders (acceleration -> capped velocity -> position)
    2. separate overlapping pursuers (optional)
    3. walls
    4. captures: closest approach of any pursuer to an active evader during the update
    5. goal: closest approach of a still-active evader to the goal during the update
Captures are checked before the goal, so a capture wins a tie. Evaders pass
through each other and through pursuers (only capture matters).
"""

from __future__ import annotations

import numpy as np

from .config import EnvConfig
from .evaders import Evader, make_evader_policy
from .observations import global_observation, global_observation_size, local_observation, local_observation_size
from .physics import action_to_unit_disk, apply_walls, clip_length, closest_approach, integrate, resolve_collisions
from .rewards import team_reward
from .spawn import spawn
from .state import Status, WorldState


class PursuitEvasionSimulator:
    def __init__(
        self,
        config: EnvConfig | None = None,
        n_envs: int = 1,
        seed: int | None = None,
        autoreset: bool = False,
        evader_policy: Evader | None = None,
    ):
        self.config = config or EnvConfig()
        self.n_envs = n_envs
        self.autoreset = autoreset
        self.evader_policy = evader_policy or make_evader_policy(
            self.config.evader_policy, **self.config.evader_policy_arguments
        )
        self.random_generator = np.random.default_rng(seed)
        self.state = WorldState.zeros(n_envs, self.config)
        self._finished = np.ones(n_envs, dtype=bool)
        self._has_reset = False

        self.local_observation_size = local_observation_size(self.config)
        self.global_observation_size = global_observation_size(self.config)
        self.action_shape = (self.config.n_pursuers, 2)

    # ------------------------------------------------------------------ API

    @property
    def finished(self) -> np.ndarray:
        """(envs,) bool copy: environments whose episode has ended (only meaningful without autoreset)."""
        return self._finished.copy()

    def reset(self, seed: int | None = None) -> dict[str, np.ndarray]:
        """Restart every environment. Passing a seed re-seeds the random generator."""
        if seed is not None:
            self.random_generator = np.random.default_rng(seed)
        spawn(self.state, self.config, self.random_generator, np.arange(self.n_envs))
        self._finished[:] = False
        self._has_reset = True
        return self.observe()

    def observe(self) -> dict[str, np.ndarray]:
        return {
            "local": local_observation(self.state, self.config),
            "global": global_observation(self.state, self.config),
        }

    def step(self, actions: np.ndarray):
        if not self._has_reset:
            raise RuntimeError("call reset() before step()")
        config, state = self.config, self.state
        actions = np.asarray(actions, dtype=np.float64)
        expected_shape = (self.n_envs, *self.action_shape)
        if actions.shape != expected_shape:
            raise ValueError(f"actions must have shape {expected_shape}, got {actions.shape}")

        running = ~self._finished  # (envs,)
        running_3d = running[:, None, None]

        # Both teams choose once per control step; the choice is held for every physics update.
        pursuer_accelerations = action_to_unit_disk(actions) * config.pursuer_max_acceleration * running_3d
        evader_commands = action_to_unit_disk(self.evader_policy.act(state, config, self.random_generator))

        newly_captured = np.zeros(self.n_envs, dtype=np.int64)
        newly_scored = np.zeros(self.n_envs, dtype=np.int64)
        pursuer_contacts = np.zeros(self.n_envs, dtype=np.int64)
        physics_time_step = config.physics_time_step

        for _ in range(config.physics_substeps):
            active = state.evader_active & running[:, None]  # (envs, evaders)
            evader_accelerations = evader_commands * config.evader_max_acceleration * active[..., None]
            previous_pursuer_positions = state.pursuer_positions.copy()
            previous_evader_positions = state.evader_positions.copy()

            # 1. move (inactive evaders and finished envs have zero acceleration and zero velocity)
            state.pursuer_positions, state.pursuer_velocities = integrate(
                state.pursuer_positions,
                state.pursuer_velocities,
                pursuer_accelerations,
                config.pursuer_max_speed,
                physics_time_step,
            )
            state.evader_positions, state.evader_velocities = integrate(
                state.evader_positions,
                state.evader_velocities,
                evader_accelerations,
                config.evader_max_speed,
                physics_time_step,
            )

            # 2. pursuer-pursuer collisions
            if config.pursuer_collisions:
                new_positions, new_velocities, contacts = resolve_collisions(
                    state.pursuer_positions, state.pursuer_velocities, config.agent_radius, config.collision_bounciness
                )
                state.pursuer_positions = np.where(running_3d, new_positions, state.pursuer_positions)
                state.pursuer_velocities = np.where(
                    running_3d, clip_length(new_velocities, config.pursuer_max_speed), state.pursuer_velocities
                )
                pursuer_contacts += contacts * running

            # 3. walls
            state.pursuer_positions, state.pursuer_velocities = apply_walls(
                state.pursuer_positions, state.pursuer_velocities, config.arena_size, config.agent_radius
            )
            state.evader_positions, state.evader_velocities = apply_walls(
                state.evader_positions, state.evader_velocities, config.arena_size, config.agent_radius
            )

            # 4. captures: closest approach for every (pursuer, evader) pair -> (envs, pursuers, evaders)
            pursuer_evader_distance = closest_approach(
                previous_pursuer_positions[:, :, None, :],
                state.pursuer_positions[:, :, None, :],
                previous_evader_positions[:, None, :, :],
                state.evader_positions[:, None, :, :],
            )
            captured = (pursuer_evader_distance <= config.capture_radius).any(axis=1) & active
            active &= ~captured

            # 5. goal (the goal does not move)
            goal = state.goal_position[:, None, :]
            goal_distance = closest_approach(previous_evader_positions, state.evader_positions, goal, goal)
            scored = (goal_distance <= config.goal_radius) & active

            state.evader_status[captured] = Status.CAPTURED
            state.evader_status[scored] = Status.SCORED
            state.evader_velocities[captured | scored] = 0.0  # freeze evaders that are out of play
            newly_captured += captured.sum(axis=1)
            newly_scored += scored.sum(axis=1)

        state.step_count += running
        reward = team_reward(newly_captured, newly_scored, config)
        terminated = running & ~state.evader_active.any(axis=1)
        truncated = running & ~terminated & (state.step_count >= config.max_steps)
        just_finished = terminated | truncated

        self._finished |= just_finished
        state.pursuer_velocities[just_finished] = 0.0
        state.evader_velocities[just_finished] = 0.0

        info: dict[str, np.ndarray] = {
            "captured": newly_captured,
            "scored": newly_scored,
            "pursuer_contacts": pursuer_contacts,
        }

        if self.autoreset and just_finished.any():
            info["final_observation"] = self.observe()
            info["final_status"] = state.evader_status.copy()
            info["final_step_count"] = state.step_count.copy()
            indices = np.flatnonzero(just_finished)
            spawn(state, config, self.random_generator, indices)
            self._finished[indices] = False

        return self.observe(), reward, terminated, truncated, info
