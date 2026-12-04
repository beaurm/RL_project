"""Action distributions that match the simulator's two-dimensional control."""

from __future__ import annotations

import torch
from stable_baselines3.common.distributions import DiagGaussianDistribution


class UnitDiskGaussianDistribution(DiagGaussianDistribution):
    """Gaussian actions smoothly squashed onto a unit disk, with its exact log density."""

    def __init__(self, action_dim: int, epsilon: float = 1e-6):
        if action_dim % 2:
            raise ValueError("Unit-disk actions must contain x/y pairs.")
        super().__init__(action_dim)
        self.n_agents = action_dim // 2
        self.epsilon = epsilon
        self.gaussian_actions: torch.Tensor | None = None

    def _squash(self, latent: torch.Tensor) -> torch.Tensor:
        vectors = latent.reshape(-1, self.n_agents, 2)
        radius = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
        scale = torch.tanh(radius) / radius.clamp_min(self.epsilon)
        scale = torch.where(radius > self.epsilon, scale, torch.ones_like(scale))
        return (vectors * scale).reshape(-1, self.action_dim)

    def sample(self) -> torch.Tensor:
        self.gaussian_actions = self.distribution.rsample()
        return self._squash(self.gaussian_actions)

    def mode(self) -> torch.Tensor:
        self.gaussian_actions = self.distribution.mean
        return self._squash(self.gaussian_actions)

    def _inverse(self, actions: torch.Tensor) -> torch.Tensor:
        vectors = actions.reshape(-1, self.n_agents, 2)
        radius = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
        bounded_radius = radius.clamp(max=1 - self.epsilon)
        latent_radius = torch.atanh(bounded_radius)
        scale = latent_radius / radius.clamp_min(self.epsilon)
        scale = torch.where(radius > self.epsilon, scale, torch.ones_like(scale))
        return (vectors * scale).reshape(-1, self.action_dim)

    def log_prob_per_agent(
        self,
        actions: torch.Tensor,
        gaussian_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        actions = actions.reshape(-1, self.action_dim)
        latent = self._inverse(actions) if gaussian_actions is None else gaussian_actions
        action_radius = torch.linalg.vector_norm(actions.reshape(-1, self.n_agents, 2), dim=-1)
        latent_radius = torch.linalg.vector_norm(latent.reshape(-1, self.n_agents, 2), dim=-1)
        bounded_radius = action_radius.clamp(max=1 - self.epsilon)
        log_jacobian = torch.log1p(-bounded_radius.square())
        log_jacobian += torch.log(bounded_radius.clamp_min(self.epsilon))
        log_jacobian -= torch.log(latent_radius.clamp_min(self.epsilon))
        gaussian_log_prob = self.distribution.log_prob(latent).reshape(-1, self.n_agents, 2).sum(dim=-1)
        return gaussian_log_prob - log_jacobian

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.log_prob_per_agent(actions).sum(dim=-1)

    def entropy(self) -> None:
        # The transformed distribution has no closed-form entropy.
        return None
