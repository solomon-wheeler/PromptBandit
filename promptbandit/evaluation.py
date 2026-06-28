from __future__ import annotations

import random

import numpy as np

from .features import FeatureEncoder
from .rewards import BayesianLinearRewardModel
from .schema import TrainingRecord


def train_test_split_records(
    records: list[TrainingRecord],
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[list[TrainingRecord], list[TrainingRecord]]:
    if not 0 <= test_size <= 1:
        raise ValueError("test_size must be between 0 and 1.")
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)
    n_test = int(round(len(shuffled) * test_size))
    return shuffled[n_test:], shuffled[:n_test]


def mean_reward(records: list[TrainingRecord]) -> float:
    return float(np.mean([record.reward for record in records])) if records else 0.0


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def offline_policy_value(
    records: list[TrainingRecord],
    policy,
    encoder: FeatureEncoder,
    reward_model: BayesianLinearRewardModel,
) -> float:
    matched = []
    for record in records:
        candidates = [record.prompt_components]
        chosen = policy.select(record.context, candidates).action
        if chosen == record.prompt_components:
            matched.append(record.reward)
    return float(np.mean(matched)) if matched else 0.0
