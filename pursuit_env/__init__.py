from gymnasium.envs.registration import register, registry

from .config import EnvConfig
from .core import PursuitEvasionSimulator
from .evaders import EVADER_POLICIES, make_evader_policy
from .gym_env import PursuitGymEnv
from .state import Status, WorldState

if "PursuitEvasion-v0" not in registry:
    register(id="PursuitEvasion-v0", entry_point="pursuit_env.gym_env:PursuitGymEnv")

__all__ = [
    "EnvConfig",
    "PursuitEvasionSimulator",
    "PursuitGymEnv",
    "Status",
    "WorldState",
    "EVADER_POLICIES",
    "make_evader_policy",
]
