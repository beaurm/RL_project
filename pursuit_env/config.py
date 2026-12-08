"""Environment configuration. Every experiment setting lives here.

An experiment is fully described by an ``EnvConfig`` plus a seed. Use
``dataclasses.replace(config, speed_ratio=2.0)`` to derive variants for sweeps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EnvConfig:
    # --- Arena: square [0, arena_size] x [0, arena_size] with solid walls ---
    arena_size: float = 10.0

    # --- Time ---
    time_step: float = 0.1  # seconds per control step: agents choose an action once per step
    physics_substeps: int = 4  # physics updates per control step (more = more accurate collisions/captures)
    max_steps: int = 300  # episode is cut off after this many control steps

    # --- Teams ---
    n_pursuers: int = 3
    n_evaders: int = 2

    # --- Pursuer movement limits (absolute units) ---
    pursuer_max_speed: float = 1.0
    pursuer_max_acceleration: float = 2.0

    # --- Evader movement limits, relative to the pursuers ---
    speed_ratio: float = 1.5  # evader max speed / pursuer max speed  (>1 means evaders are faster)
    acceleration_ratio: float = 1.0  # evader max acceleration / pursuer max acceleration

    # --- Geometry ---
    agent_radius: float = 0.1  # body radius, used for walls and pursuer-pursuer contact
    capture_radius: float = 0.3  # pursuer-evader distance (center to center) that counts as a capture
    goal_radius: float = 0.5  # evader-goal distance (center to center) that counts as scoring
    evader_collision_radius: float = 0.2  # evader-evader collision event radius

    # --- Pursuer-pursuer collisions ---
    pursuer_collisions: bool = True
    collision_bounciness: float = 0.0  # 0 = they stop on contact, 1 = perfect bounce

    # --- Spawning (distances measured from the goal) ---
    goal_at_center: bool = True
    goal_margin: float = 3.0  # if the goal is random: minimum distance from the walls
    pursuer_spawn_radius: float = 1.5  # pursuers start anywhere within this distance of the goal
    evader_spawn_min_distance: float = 3.5  # evaders start in a ring between these two distances
    evader_spawn_max_distance: float = 4.5

    # --- Negative of the paper's evader-team event reward ---
    reward_evader_success: float = 30.0
    reward_evader_collision: float = 5.0
    reward_capture: float = 30.0
    reward_evader_boundary: float = 5.0
    reward_pursuer_collision: float = 20.0

    # --- addition to the paper's reward, gives reward every survived step ---
    reward_survival: float = 0.0

    # --- Scripted evader behaviour (see pursuit_env.evaders.EVADER_POLICIES) ---
    evader_policy: str = "goal_seeker"
    evader_policy_arguments: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        must_be_positive = {
            "arena_size": self.arena_size,
            "time_step": self.time_step,
            "pursuer_max_speed": self.pursuer_max_speed,
            "pursuer_max_acceleration": self.pursuer_max_acceleration,
            "speed_ratio": self.speed_ratio,
            "acceleration_ratio": self.acceleration_ratio,
            "capture_radius": self.capture_radius,
            "goal_radius": self.goal_radius,
            "evader_collision_radius": self.evader_collision_radius,
        }
        for name, value in must_be_positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")
        if self.physics_substeps < 1 or self.max_steps < 1:
            raise ValueError("physics_substeps and max_steps must be >= 1")
        if self.n_pursuers < 1 or self.n_evaders < 1:
            raise ValueError("need at least one pursuer and one evader")
        if self.reward_survival < 0:
            raise ValueError("reward_survival must be >= 0")
        if not 0.0 <= self.collision_bounciness <= 1.0:
            raise ValueError("collision_bounciness must be in [0, 1]")
        if self.evader_spawn_min_distance > self.evader_spawn_max_distance:
            raise ValueError("evader_spawn_min_distance must be <= evader_spawn_max_distance")
        if self.evader_spawn_min_distance <= self.pursuer_spawn_radius + self.capture_radius:
            raise ValueError("evaders could spawn already captured; increase evader_spawn_min_distance")
        if self.evader_spawn_min_distance <= self.goal_radius:
            raise ValueError("evaders could spawn inside the goal; increase evader_spawn_min_distance")

    @property
    def evader_max_speed(self) -> float:
        return self.speed_ratio * self.pursuer_max_speed

    @property
    def evader_max_acceleration(self) -> float:
        return self.acceleration_ratio * self.pursuer_max_acceleration

    @property
    def physics_time_step(self) -> float:
        return self.time_step / self.physics_substeps
