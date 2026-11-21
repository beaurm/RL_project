"""Matplotlib visualisation. Requires the ``render`` extra.

Typical use: record one episode per agent with ``record_episode`` (same seed
means same starting positions), then ``animate`` them side by side.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .agents import Agent
from .config import EnvConfig
from .core import PursuitEvasionSimulator
from .state import Status

Frame = dict[str, Any]

STATUS_COLOR = {Status.ACTIVE: "tab:red", Status.CAPTURED: "0.6", Status.SCORED: "gold"}


def snapshot(simulator: PursuitEvasionSimulator, env_index: int = 0) -> Frame:
    state = simulator.state
    return {
        "pursuer_positions": state.pursuer_positions[env_index].copy(),
        "evader_positions": state.evader_positions[env_index].copy(),
        "evader_status": state.evader_status[env_index].copy(),
        "goal_position": state.goal_position[env_index].copy(),
        "step_count": int(state.step_count[env_index]),
    }


def record_episode(config: EnvConfig, agent: Agent, seed: int | None = None) -> list[Frame]:
    """Run one episode with ``agent`` driving the pursuers and record every step."""
    simulator = PursuitEvasionSimulator(config, n_envs=1)
    observation = simulator.reset(seed)
    agent.reset(1, seed)
    frames = [snapshot(simulator)]
    while not simulator.finished[0]:
        observation, *_ = simulator.step(agent.act(observation, simulator.state))
        frames.append(snapshot(simulator))
    return frames


class _Panel:
    """Everything drawn for one agent's episode in one subplot."""

    def __init__(self, subplot, name: str, frames: list[Frame], config: EnvConfig, trail_length: int):
        from matplotlib.patches import Circle

        self.frames, self.name, self.trail_length = frames, name, trail_length
        arena = config.arena_size
        n_pursuers, n_evaders = len(frames[0]["pursuer_positions"]), len(frames[0]["evader_positions"])
        subplot.set_xlim(0, arena)
        subplot.set_ylim(0, arena)
        subplot.set_aspect("equal")
        subplot.set_xticks([])
        subplot.set_yticks([])
        subplot.add_patch(Circle(frames[0]["goal_position"], config.goal_radius, color="tab:green", alpha=0.3))
        self.pursuer_bodies = [
            subplot.add_patch(Circle((0, 0), config.agent_radius, color="tab:blue")) for _ in range(n_pursuers)
        ]
        self.capture_rings = [
            subplot.add_patch(Circle((0, 0), config.capture_radius, fill=False, ls="--", lw=0.8, color="tab:blue"))
            for _ in range(n_pursuers)
        ]
        self.evader_bodies = [
            subplot.add_patch(Circle((0, 0), config.agent_radius, color="tab:red")) for _ in range(n_evaders)
        ]
        self.pursuer_trails = [subplot.plot([], [], color="tab:blue", lw=0.8, alpha=0.5)[0] for _ in range(n_pursuers)]
        self.evader_trails = [subplot.plot([], [], color="tab:red", lw=0.8, alpha=0.5)[0] for _ in range(n_evaders)]
        self.title = subplot.set_title("", fontsize=10)

    def draw(self, frame_index: int) -> None:
        frame_index = min(frame_index, len(self.frames) - 1)  # finished episodes hold their last frame
        frame = self.frames[frame_index]
        recent = self.frames[max(0, frame_index - self.trail_length) : frame_index + 1]
        for i, (body, ring, trail) in enumerate(zip(self.pursuer_bodies, self.capture_rings, self.pursuer_trails)):
            body.center = ring.center = frame["pursuer_positions"][i]
            history = np.array([f["pursuer_positions"][i] for f in recent])
            trail.set_data(history[:, 0], history[:, 1])
        for i, (body, trail) in enumerate(zip(self.evader_bodies, self.evader_trails)):
            body.center = frame["evader_positions"][i]
            body.set_color(STATUS_COLOR[Status(frame["evader_status"][i])])
            history = np.array([f["evader_positions"][i] for f in recent])
            trail.set_data(history[:, 0], history[:, 1])
        n_captured = int((frame["evader_status"] == Status.CAPTURED).sum())
        n_scored = int((frame["evader_status"] == Status.SCORED).sum())
        done = "  (done)" if frame_index == len(self.frames) - 1 else ""
        self.title.set_text(
            f"{self.name}\nstep={frame['step_count']}  captured={n_captured}  scored={n_scored}{done}"
        )


def animate(
    runs: list[tuple[str, list[Frame]]],
    config: EnvConfig,
    save_path: str | None = None,
    frames_per_second: int = 20,
    trail_length: int = 40,
):
    """Animate one or more (name, frames) runs side by side.

    Shows a window, or saves to .gif / .mp4 if ``save_path`` is given.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    n_runs = len(runs)
    columns = min(n_runs, 3)
    rows = (n_runs + columns - 1) // columns
    figure, subplots = plt.subplots(
        rows, columns, figsize=(4.5 * columns, 4.8 * rows), squeeze=False, layout="constrained"
    )
    for unused in subplots.flat[n_runs:]:
        unused.axis("off")
    panels = [
        _Panel(subplot, name, frames, config, trail_length) for subplot, (name, frames) in zip(subplots.flat, runs)
    ]
    n_frames = max(len(frames) for _, frames in runs)
    for panel in panels:
        panel.draw(0)  # fill titles before the first layout pass

    def update(frame_index: int):
        for panel in panels:
            panel.draw(frame_index)
        return []

    animation = FuncAnimation(figure, update, frames=n_frames, interval=1000 / frames_per_second)
    if save_path:
        if save_path.endswith(".gif"):
            animation.save(save_path, writer=PillowWriter(fps=frames_per_second))
        else:
            animation.save(save_path, fps=frames_per_second)  # default writer, needs ffmpeg for .mp4
        plt.close(figure)
    else:
        plt.show()
    return animation
