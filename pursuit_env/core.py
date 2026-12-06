"""Pursuit-evasion simulator for a batch of environments.

Runs ``n_envs`` independent episodes side by side. The agent only controls
the pursuers; evaders are driven by a scripted policy owned by the simulator.

The world is read directly from ``simulator.state`` (see state.py).

Step contract (every array starts with an "envs" dimension, one entry per game)::

    reward, terminated, truncated, info = simulator.step(actions)

    actions     (envs, pursuers, 2)  values in [-1, 1]: acceleration as a fraction of the max
    reward      (envs,)  team reward for this step
    terminated  (envs,)  an evader scores or all evaders are captured
    truncated   (envs,)  hit max_steps without a score or full capture

Without ``autoreset``, a finished environment stays frozen: further steps
leave it unchanged and give reward 0 until ``reset()``.
With ``autoreset=True``, finished environments restart at the end of the
step; ``simulator.state`` then shows the new episode and a copy of the
finished one's last state is in ``info["final_state"]``.

Each control step is split into ``physics_substeps`` physics updates, each doing:
    1. move pursuers and active evaders (acceleration -> capped velocity -> position)
    2. separate overlapping pursuers (optional)
    3. walls
    4. captures: closest approach of any pursuer to an active evader during the update
    5. goal: closest approach of a still-active evader to the goal during the update
Captures are checked before the goal, so a capture wins a tie. Evaders pass
through each other; the first close contact or wall contact per affected evader
in an episode counts as a reward event without changing the motion.
"""

from __future__ import annotations

import numpy as np

from .config import EnvConfig
from .evaders import Evader, make_evader_policy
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
        self._evader_speed_ratio = self.config.speed_ratio
        self.evader_policy = evader_policy or make_evader_policy(
            self.config.evader_policy, **self.config.evader_policy_arguments
        )
        self.random_generator = np.random.default_rng(seed)
        self.state = WorldState.zeros(n_envs, self.config)
        self._evader_collision_recorded = np.zeros((n_envs, self.config.n_evaders), dtype=bool)
        self._evader_boundary_recorded = np.zeros((n_envs, self.config.n_evaders), dtype=bool)
        self._pursuer_collision_recorded = np.zeros((n_envs, self.config.n_pursuers), dtype=bool)
        self._finished = np.ones(n_envs, dtype=bool)
        self._has_reset = False
        self.action_shape = (self.config.n_pursuers, 2)

    # ------------------------------------------------------------------ API

    @property
    def finished(self) -> np.ndarray:
        """(envs,) bool copy: environments whose episode has ended (only meaningful without autoreset)."""
        return self._finished.copy()

    def reset(self, seed: int | None = None) -> WorldState:
        """Restart every environment. Passing a seed re-seeds the random generator."""
        if seed is not None:
            self.random_generator = np.random.default_rng(seed)
        spawn(self.state, self.config, self.random_generator, np.arange(self.n_envs))
        self._evader_collision_recorded.fill(False)
        self._evader_boundary_recorded.fill(False)
        self._pursuer_collision_recorded.fill(False)
        self._finished[:] = False
        self._has_reset = True
        return self.state

    def set_evader_speed_ratio(self, speed_ratio: float) -> None:
        """Set the evaders' current speed cap, up to the configured maximum."""
        if not np.isfinite(speed_ratio) or not 0.0 <= speed_ratio <= self.config.speed_ratio:
            raise ValueError("evader speed ratio must be finite and within the configured range")
        self._evader_speed_ratio = float(speed_ratio)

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
        evader_collision_events = np.zeros((self.n_envs, config.n_evaders), dtype=bool)
        evader_boundary_events = np.zeros((self.n_envs, config.n_evaders), dtype=bool)
        pursuer_collision_events = np.zeros((self.n_envs, config.n_pursuers), dtype=bool)
        physics_time_step = config.physics_time_step
        evader_pair_mask = ~np.eye(config.n_evaders, dtype=bool)[None, :, :]
        pursuer_pair_mask = ~np.eye(config.n_pursuers, dtype=bool)[None, :, :]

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
                self._evader_speed_ratio * config.pursuer_max_speed,
                physics_time_step,
            )

            # Record the paper's evader-evader collision event during this step.
            if config.n_evaders > 1:
                evader_pair_distance = closest_approach(
                    previous_evader_positions[:, :, None, :],
                    state.evader_positions[:, :, None, :],
                    previous_evader_positions[:, None, :, :],
                    state.evader_positions[:, None, :, :],
                )
                active_pairs = active[:, :, None] & active[:, None, :]
                evader_contacts = (
                    (evader_pair_distance < config.evader_collision_radius)
                    & active_pairs
                    & evader_pair_mask
                )
                evader_collision_events |= evader_contacts.any(axis=2)

            # Walls stop agents in this simulator; an attempted crossing counts as
            # the paper's evader boundary event.
            low, high = config.agent_radius, config.arena_size - config.agent_radius
            outside_walls = (
                (state.evader_positions < low) | (state.evader_positions > high)
            ).any(axis=-1)
            evader_boundary_events |= outside_walls & active

            # 2. pursuer-pursuer collisions
            if config.pursuer_collisions:
                pursuer_offset = state.pursuer_positions[:, :, None, :] - state.pursuer_positions[:, None, :, :]
                pursuer_distance = np.linalg.norm(pursuer_offset, axis=-1)
                touching = (pursuer_distance < 2 * config.agent_radius) & pursuer_pair_mask
                pursuer_collision_events |= touching.any(axis=2) & running[:, None]
                new_positions, new_velocities, _ = resolve_collisions(
                    state.pursuer_positions, state.pursuer_velocities, config.agent_radius, config.collision_bounciness
                )
                state.pursuer_positions = np.where(running_3d, new_positions, state.pursuer_positions)
                state.pursuer_velocities = np.where(
                    running_3d, clip_length(new_velocities, config.pursuer_max_speed), state.pursuer_velocities
                )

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
        all_captured = np.all(state.evader_status == Status.CAPTURED, axis=1)
        terminated = running & ((newly_scored > 0) | all_captured)
        truncated = running & ~terminated & (state.step_count >= config.max_steps)

        survived_steps = (running & (newly_scored == 0)).astype(np.float64)
        survived_steps += np.where(
            running & all_captured & (newly_scored == 0),
            np.maximum(config.max_steps - state.step_count, 0),
            0,
        )
        new_evader_collisions = evader_collision_events & ~self._evader_collision_recorded
        new_evader_boundaries = evader_boundary_events & ~self._evader_boundary_recorded
        new_pursuer_collisions = pursuer_collision_events & ~self._pursuer_collision_recorded
        self._evader_collision_recorded |= evader_collision_events
        self._evader_boundary_recorded |= evader_boundary_events
        self._pursuer_collision_recorded |= pursuer_collision_events
        reward = team_reward(
            newly_captured,
            newly_scored,
            new_evader_collisions.sum(axis=1),
            new_evader_boundaries.sum(axis=1),
            new_pursuer_collisions.sum(axis=1),
            survived_steps,
            config,
        )
        just_finished = terminated | truncated

        self._finished |= just_finished
        state.pursuer_velocities[just_finished] = 0.0
        state.evader_velocities[just_finished] = 0.0

        info: dict[str, np.ndarray] = {
            "captured": newly_captured,
            "scored": newly_scored,
            "evader_contacts": new_evader_collisions.sum(axis=1),
            "evader_boundary_hits": new_evader_boundaries.sum(axis=1),
            "pursuer_contacts": new_pursuer_collisions.sum(axis=1),
        }

        if self.autoreset and just_finished.any():
            info["final_state"] = state.copy()
            indices = np.flatnonzero(just_finished)
            spawn(state, config, self.random_generator, indices)
            self._evader_collision_recorded[indices] = False
            self._evader_boundary_recorded[indices] = False
            self._pursuer_collision_recorded[indices] = False
            self._finished[indices] = False

        return reward, terminated, truncated, info
