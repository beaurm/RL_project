"""Pursuer agent interface and loader.

An *agent* controls the whole pursuer team for a batch of environments.
Every pursuer controller (scripted baseline, random, trained network) is an
agent living in its own Python file, normally in the project's ``agents/`` folder.

Agent files must define::

    def make_agent(config: EnvConfig) -> Agent: ...

``config`` gives the team sizes, speeds, etc. A learned agent would build its
network and load its weights here.
"""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .config import EnvConfig
from .state import WorldState

AGENTS_DIRECTORY = Path(__file__).resolve().parents[1] / "agents"


class Agent(ABC):
    def reset(self, n_envs: int, seed: int | None = None) -> None:
        """Called at the start of every run. Override to reset internal memory / randomness."""

    @abstractmethod
    def act(self, observation: dict[str, np.ndarray], state: WorldState) -> np.ndarray:
        """Return pursuer actions, shape (envs, pursuers, 2), values in [-1, 1].

        observation["local"]   one vector per pursuer: what a learned policy should use
        observation["global"]  whole state as one vector per env: for a centralized critic
        state                  the raw world state with exact positions: for scripted baselines only
        (see pursuit_env/observations.py for what the vectors contain)
        """


def resolve_agent_path(name: str) -> Path:
    """``foo`` or ``foo.py`` -> that path if it exists, else ``<project>/agents/foo.py``."""
    if not name.endswith(".py"):
        name += ".py"
    for path in (Path(name), AGENTS_DIRECTORY / name):
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"agent file not found: {name} (also looked in {AGENTS_DIRECTORY})")


def list_agent_files() -> list[str]:
    """Names of every agent file in ``agents/``."""
    return sorted(p.name for p in AGENTS_DIRECTORY.glob("*.py") if not p.name.startswith("_"))


def agent_display_name(name: str) -> str:
    return Path(name).stem


def load_agent(name: str, config: EnvConfig) -> Agent:
    """Import an agent file and build the agent with its ``make_agent(config)``."""
    path = resolve_agent_path(name)
    module_spec = importlib.util.spec_from_file_location(f"_agent_{path.stem}", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    if not hasattr(module, "make_agent"):
        raise AttributeError(f"{name} must define make_agent(config) -> Agent")
    agent = module.make_agent(config)
    if not callable(getattr(agent, "act", None)):
        raise TypeError(f"make_agent in {name} returned {type(agent).__name__}, which has no act()")
    return agent
