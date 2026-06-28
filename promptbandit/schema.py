from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class Trace:
    id: str
    action: dict[str, str]
    context: dict[str, Any]
    prompt_hash: str
    policy_name: str
    policy_version: str | None = None
    propensity: float | None = None


@dataclass
class InteractionRecord:
    interaction_id: str
    timestamp: str
    user_query: str
    context: dict[str, Any]
    resources: list[dict[str, Any]]
    prompt_components: dict[str, str]
    rendered_prompt_hash: str
    rendered_prompt: str | None
    policy: dict[str, Any]
    model_response: str | None = None
    feedback: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FeedbackRecord:
    interaction_id: str
    reward: float
    feedback_type: str
    comment: str | None = None
    rating: float | None = None
    copied: bool | None = None
    regenerated: bool | None = None
    timestamp: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingRecord:
    interaction_id: str
    user_query: str
    context: dict[str, Any]
    resources: list[dict[str, Any]]
    prompt_components: dict[str, str]
    reward: float
    feedback_type: str
    metadata: dict[str, Any] | None = None
