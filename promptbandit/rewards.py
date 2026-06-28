from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def clamp_reward(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def reward_from_feedback(
    reward: float | None = None,
    feedback_type: str | None = None,
    rating: float | None = None,
    copied: bool | None = None,
    regenerated: bool | None = None,
) -> float:
    if reward is None:
        if feedback_type == "thumbs_up":
            base = 1.0
        elif feedback_type == "thumbs_down":
            base = 0.0
        elif rating is not None:
            base = float(rating) / 5.0
        else:
            base = 1.0
    else:
        base = float(reward)
    if rating is not None and reward is None and feedback_type not in {"thumbs_up", "thumbs_down"}:
        base = float(rating) / 5.0
    if copied is True:
        base += 0.1
    if regenerated is True:
        base -= 0.2
    return clamp_reward(base)


@dataclass
class BayesianLinearRewardModel:
    n_features: int = 0
    lambda_: float = 1.0

    def __post_init__(self) -> None:
        self.A = self.lambda_ * np.eye(self.n_features)
        self.b = np.zeros(self.n_features)
        self.theta = np.zeros(self.n_features)

    def ensure_dim(self, n_features: int) -> None:
        if n_features <= self.n_features:
            return
        old = self.n_features
        A = self.lambda_ * np.eye(n_features)
        A[:old, :old] = self.A
        b = np.zeros(n_features)
        b[:old] = self.b
        theta = np.zeros(n_features)
        theta[:old] = self.theta
        self.n_features = n_features
        self.A = A
        self.b = b
        self.theta = theta

    @property
    def A_inv(self) -> np.ndarray:
        if self.n_features == 0:
            return np.zeros((0, 0))
        return np.linalg.pinv(self.A)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesianLinearRewardModel":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        self.n_features = X.shape[1]
        self.A = self.lambda_ * np.eye(self.n_features) + X.T @ X
        self.b = X.T @ y
        self.theta = np.linalg.pinv(self.A) @ self.b
        return self

    def update(self, phi: np.ndarray, reward: float) -> None:
        phi = np.asarray(phi, dtype=float).reshape(-1)
        self.ensure_dim(len(phi))
        self.A += np.outer(phi, phi)
        self.b += clamp_reward(reward) * phi
        self.theta = np.linalg.pinv(self.A) @ self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        self.ensure_dim(X.shape[1])
        return X @ self.theta
