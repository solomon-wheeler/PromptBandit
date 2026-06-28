from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .evaluation import mae, mean_reward, rmse
from .features import FeatureEncoder
from .policies import LinUCBPolicy, ThompsonSamplingPolicy
from .reports import component_report
from .rewards import BayesianLinearRewardModel
from .schema import TrainingRecord
from .slots import PromptSpace
from .storage import StorageBackend, storage_from_uri


@dataclass
class TrainingResult:
    encoder: FeatureEncoder
    reward_model: BayesianLinearRewardModel
    policy: LinUCBPolicy | ThompsonSamplingPolicy
    metrics: dict[str, float]
    report: dict
    records: list[TrainingRecord]


class PromptBanditTrainer:
    def __init__(
        self,
        prompt_space: PromptSpace | None = None,
        policy: str = "linucb",
        alpha: float = 1.0,
        lambda_: float = 1.0,
    ):
        self.prompt_space = prompt_space
        self.policy_name = policy
        self.alpha = alpha
        self.lambda_ = lambda_

    def _policy(self, reward_model: BayesianLinearRewardModel, encoder: FeatureEncoder):
        if self.policy_name == "linucb":
            return LinUCBPolicy(reward_model, encoder, alpha=self.alpha)
        if self.policy_name in {"thompson", "thompson_sampling"}:
            return ThompsonSamplingPolicy(reward_model, encoder)
        raise ValueError("Unsupported policy.")

    def train(self, records: list[TrainingRecord]) -> TrainingResult:
        encoder = FeatureEncoder(self.prompt_space)
        X = encoder.fit_transform(records)
        y = np.array([record.reward for record in records], dtype=float)
        reward_model = BayesianLinearRewardModel(X.shape[1], lambda_=self.lambda_)
        if len(records):
            reward_model.fit(X, y)
            pred = reward_model.predict(X)
        else:
            pred = np.array([])
        policy = self._policy(reward_model, encoder)
        metrics = {
            "n_records": float(len(records)),
            "mean_reward": mean_reward(records),
            "rmse": rmse(y, pred) if len(records) else 0.0,
            "mae": mae(y, pred) if len(records) else 0.0,
        }
        report = component_report(reward_model, encoder.feature_names)
        return TrainingResult(encoder, reward_model, policy, metrics, report, records)

    def train_from_storage(self, storage: str | StorageBackend) -> TrainingResult:
        backend = storage_from_uri(storage)
        return self.train(backend.load_training_records())
