"""Shared pursuer actor with a centralized value function."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch.nn import functional as F
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn

from .distributions import UnitDiskGaussianDistribution


def make_mlp(
    input_size: int,
    hidden_sizes: Sequence[int],
    output_size: int,
    activation: type[nn.Module],
) -> nn.Sequential:
    layers: list[nn.Module] = []
    for size in hidden_sizes:
        layers.extend((nn.Linear(input_size, size), activation()))
        input_size = size
    layers.append(nn.Linear(input_size, output_size))
    return nn.Sequential(*layers)


class PursuerActors(nn.Module):
    """Produce one action per pursuer from an agent-centred global view."""

    def __init__(
        self,
        observation_size: int,
        n_pursuers: int,
        n_evaders: int,
        actor_hidden_sizes: Sequence[int],
        critic_hidden_sizes: Sequence[int],
        activation: type[nn.Module],
        target_assignment: bool,
    ):
        super().__init__()
        expected_size = 4 * n_pursuers + 5 * n_evaders + 3
        if observation_size != expected_size:
            raise ValueError(f"Expected {expected_size} observation values, got {observation_size}.")

        self.n_pursuers = n_pursuers
        self.n_evaders = n_evaders
        self.target_assignment = target_assignment
        self.latent_dim_pi = n_pursuers * 2
        self.latent_dim_vf = 1
        actor_observation_size = observation_size + (n_evaders if target_assignment else 0)
        self.actor = make_mlp(actor_observation_size, actor_hidden_sizes, 2, activation)
        self.critic = make_mlp(observation_size, critic_hidden_sizes, 1, activation)

    def _actor_observations(self, observation: torch.Tensor) -> list[torch.Tensor]:
        count = self.n_pursuers
        positions = observation[..., : 2 * count].reshape(-1, count, 2)
        velocities = observation[..., 2 * count : 4 * count].reshape(-1, count, 2)
        pursuers = torch.cat((positions, velocities), dim=-1)
        other_features = observation[..., 4 * count :]
        targets = self._target_assignments(observation) if self.target_assignment else None

        views = []
        for agent in range(count):
            others = torch.cat((pursuers[:, :agent], pursuers[:, agent + 1 :]), dim=1)
            parts = (pursuers[:, agent], others.flatten(start_dim=1), other_features)
            if targets is not None:
                parts += (targets[:, agent],)
            views.append(torch.cat(parts, dim=-1))
        return views

    def _target_assignments(self, observation: torch.Tensor) -> torch.Tensor:
        """Assign active evaders to nearby pursuers as an actor input cue."""
        count, n_evaders = self.n_pursuers, self.n_evaders
        pursuer_positions = observation[..., : 2 * count].reshape(-1, count, 2)
        start = 4 * count
        evader_positions = observation[..., start : start + 2 * n_evaders].reshape(-1, n_evaders, 2)
        active_start = start + 4 * n_evaders
        active = observation[..., active_start : active_start + n_evaders] > 0.5
        distance = (pursuer_positions[:, :, None, :] - evader_positions[:, None, :, :]).square().sum(dim=-1)

        available_pursuers = torch.ones_like(pursuer_positions[..., 0], dtype=torch.bool)
        available_evaders = active.clone()
        assignments = observation.new_zeros((observation.shape[0], count, n_evaders))

        for _ in range(min(count, n_evaders)):
            pairs = distance.masked_fill(~available_pursuers[:, :, None], torch.inf)
            pairs = pairs.masked_fill(~available_evaders[:, None, :], torch.inf)
            closest, pair_index = pairs.flatten(start_dim=1).min(dim=1)
            valid = torch.isfinite(closest)
            pursuer_index = pair_index // n_evaders
            evader_index = pair_index % n_evaders
            pursuer_mask = F.one_hot(pursuer_index, count).bool() & valid[:, None]
            evader_mask = F.one_hot(evader_index, n_evaders).bool() & valid[:, None]
            available_pursuers &= ~pursuer_mask
            available_evaders &= ~evader_mask
            assigned = F.one_hot(evader_index, n_evaders).to(observation.dtype)
            assigned *= valid[:, None].to(observation.dtype)
            assignments.scatter_add_(
                1,
                pursuer_index[:, None, None].expand(-1, 1, n_evaders),
                assigned[:, None, :],
            )

        for pursuer_index in range(count):
            waiting = available_pursuers[:, pursuer_index]
            remaining = distance[:, pursuer_index].masked_fill(~active, torch.inf)
            closest, evader_index = remaining.min(dim=1)
            valid = waiting & torch.isfinite(closest)
            assigned = F.one_hot(evader_index, n_evaders).to(observation.dtype)
            assignments[:, pursuer_index] += assigned * valid[:, None].to(observation.dtype)

        return assignments

    def forward_actor(self, observation: torch.Tensor) -> torch.Tensor:
        views = self._actor_observations(observation)
        actions = [self.actor(view) for view in views]
        return torch.cat(actions, dim=-1)

    def forward_critic(self, observation: torch.Tensor) -> torch.Tensor:
        return self.critic(observation)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(observation), self.forward_critic(observation)


class MAPPOPolicy(ActorCriticPolicy):
    """Parameter-shared actors with a centralized value function."""

    def __init__(
        self,
        *args,
        n_evaders: int = 2,
        actor_hidden_sizes: Sequence[int] = (128, 128),
        critic_hidden_sizes: Sequence[int] = (128, 128),
        target_assignment: bool = True,
        min_std: float | None = None,
        **kwargs,
    ):
        if min_std is not None and min_std <= 0:
            raise ValueError("min_std must be > 0 (or None for no floor).")
        self.min_std = None if min_std is None else float(min_std)
        self.n_evaders = int(n_evaders)
        self.actor_hidden_sizes = tuple(int(size) for size in actor_hidden_sizes)
        self.critic_hidden_sizes = tuple(int(size) for size in critic_hidden_sizes)
        self.target_assignment = bool(target_assignment)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        n_pursuers = self.action_space.shape[0]
        self.mlp_extractor = PursuerActors(
            observation_size=self.features_dim,
            n_pursuers=n_pursuers,
            n_evaders=self.n_evaders,
            actor_hidden_sizes=self.actor_hidden_sizes,
            critic_hidden_sizes=self.critic_hidden_sizes,
            activation=self.activation_fn,
            target_assignment=self.target_assignment,
        )

    def _build(self, lr_schedule) -> None:
        self._build_mlp_extractor()
        if not isinstance(self.action_dist, DiagGaussianDistribution):
            raise TypeError("MAPPOPolicy requires continuous Box actions.")
        self.action_dist = UnitDiskGaussianDistribution(self.action_dist.action_dim)
        self.action_net = nn.Identity()
        self.value_net = nn.Identity()
        self.log_std = nn.Parameter(torch.full((2,), self.log_std_init))
        self.apply_std_floor()
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    def apply_std_floor(self) -> None:
        """Raise the exploration std back to min_std if it fell below; call after each optimizer step."""
        if self.min_std is not None:
            with torch.no_grad():
                self.log_std.clamp_(min=math.log(self.min_std))

    def _per_agent_log_prob(
        self,
        distribution: UnitDiskGaussianDistribution,
        actions: torch.Tensor,
        gaussian_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return distribution.log_prob_per_agent(actions, gaussian_actions)

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = self._per_agent_log_prob(distribution, actions, distribution.gaussian_actions)
        values = self.value_net(latent_vf)
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, values, log_prob

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features)
        actions = actions.reshape((-1, self.action_dist.action_dim))
        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = self._per_agent_log_prob(distribution, actions)
        entropy = distribution.entropy()
        return self.value_net(latent_vf), log_prob, entropy

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor):
        mean_actions = self.action_net(latent_pi)
        log_std = self.log_std.repeat(self.action_space.shape[0])
        return self.action_dist.proba_distribution(mean_actions, log_std)

    def _get_constructor_parameters(self) -> dict:
        parameters = super()._get_constructor_parameters()
        parameters.update(
            n_evaders=self.n_evaders,
            actor_hidden_sizes=self.actor_hidden_sizes,
            critic_hidden_sizes=self.critic_hidden_sizes,
            target_assignment=self.target_assignment,
            min_std=self.min_std,
        )
        return parameters
