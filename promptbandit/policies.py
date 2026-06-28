from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .features import FeatureEncoder
from .rewards import BayesianLinearRewardModel


@dataclass
class PolicyChoice:
    action: dict[str, str]
    score: float
    propensity: float | None = None


@dataclass
class LinUCBPolicy:
    reward_model: BayesianLinearRewardModel
    encoder: FeatureEncoder
    alpha: float = 1.0
    name: str = "linucb"
    version: str = "policy_0001"

    def score(self, context: dict[str, Any], action: dict[str, str]) -> float:
        phi = self.encoder.transform_one(context, action)
        self.reward_model.ensure_dim(len(phi))
        mean = float(phi @ self.reward_model.theta)
        uncertainty = float(np.sqrt(max(0.0, phi @ self.reward_model.A_inv @ phi)))
        return mean + self.alpha * uncertainty

    def select(
        self, context: dict[str, Any], candidates: list[dict[str, str]]
    ) -> PolicyChoice:
        if not candidates:
            raise ValueError("Policy requires at least one candidate action.")
        scored = [(self.score(context, action), action) for action in candidates]
        best_score, best_action = max(scored, key=lambda item: item[0])
        return PolicyChoice(best_action, best_score, propensity=None)


@dataclass
class ThompsonSamplingPolicy:
    reward_model: BayesianLinearRewardModel
    encoder: FeatureEncoder
    variance: float = 1.0
    seed: int | None = None
    name: str = "thompson"
    version: str = "policy_0001"

    def select(
        self, context: dict[str, Any], candidates: list[dict[str, str]]
    ) -> PolicyChoice:
        if not candidates:
            raise ValueError("Policy requires at least one candidate action.")
        rng = np.random.default_rng(self.seed)
        cov = self.variance * self.reward_model.A_inv
        if cov.size == 0:
            theta = np.zeros(0)
        else:
            theta = rng.multivariate_normal(self.reward_model.theta, cov)
        scored: list[tuple[float, dict[str, str]]] = []
        for action in candidates:
            phi = self.encoder.transform_one(context, action)
            self.reward_model.ensure_dim(len(phi))
            if len(theta) != len(phi):
                theta = np.pad(theta, (0, len(phi) - len(theta)))
            scored.append((float(phi @ theta), action))
        best_score, best_action = max(scored, key=lambda item: item[0])
        return PolicyChoice(best_action, best_score, propensity=None)
