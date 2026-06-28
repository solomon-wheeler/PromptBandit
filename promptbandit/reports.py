from __future__ import annotations

from typing import Any

import numpy as np

from .features import FeatureEncoder
from .rewards import BayesianLinearRewardModel


def component_report(
    reward_model: BayesianLinearRewardModel,
    feature_names: list[str],
    top_n: int = 20,
) -> dict[str, list[dict]]:
    weights = reward_model.theta[: len(feature_names)]
    rows = [
        {"feature": name, "weight": float(weight)}
        for name, weight in zip(feature_names, weights, strict=False)
        if "component." in name
    ]
    positives = sorted([row for row in rows if row["weight"] >= 0], key=lambda r: r["weight"], reverse=True)
    negatives = sorted([row for row in rows if row["weight"] < 0], key=lambda r: r["weight"])
    return {"positive": positives[:top_n], "negative": negatives[:top_n]}


def explain_recommendation(
    context: dict[str, Any],
    action: dict[str, str],
    encoder: FeatureEncoder,
    reward_model: BayesianLinearRewardModel,
    top_n: int = 10,
) -> dict:
    phi = encoder.transform_one(context, action)
    reward_model.ensure_dim(len(phi))
    contributions = phi * reward_model.theta[: len(phi)]
    ranked = np.argsort(np.abs(contributions))[::-1]
    why = [
        {"feature": encoder.feature_names[i], "weight": float(contributions[i])}
        for i in ranked[:top_n]
        if contributions[i] != 0
    ]
    return {
        "recommended_action": action,
        "score": float(phi @ reward_model.theta[: len(phi)]),
        "why": why,
    }
