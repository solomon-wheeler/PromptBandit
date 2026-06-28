from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any

from .features import FeatureEncoder
from .policies import LinUCBPolicy, ThompsonSamplingPolicy
from .rewards import BayesianLinearRewardModel, reward_from_feedback
from .schema import FeedbackRecord, InteractionRecord, Trace
from .slots import PromptSpace
from .storage import StorageBackend, storage_from_uri
from .template import PromptTemplate


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _prompt_hash(prompt: str) -> str:
    return "sha256:" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()


class PromptBandit:
    def __init__(
        self,
        prompt_space: PromptSpace,
        template: PromptTemplate,
        storage: str | StorageBackend = "jsonl://promptbandit_feedback.jsonl",
        policy: str | LinUCBPolicy | ThompsonSamplingPolicy = "linucb",
        alpha: float = 1.0,
        lambda_: float = 1.0,
        store_rendered_prompt: bool = False,
    ):
        self.prompt_space = prompt_space
        self.template = template
        self.storage = storage_from_uri(storage)
        self.encoder = FeatureEncoder(prompt_space)
        self.reward_model = BayesianLinearRewardModel(len(self.encoder.feature_names), lambda_=lambda_)
        self.store_rendered_prompt = store_rendered_prompt
        self.policy = self._build_policy(policy, alpha)

        for record in self.storage.load_training_records():
            self.encoder.ensure_features(record.context, record.prompt_components)
            self.reward_model.ensure_dim(len(self.encoder.feature_names))
            self.reward_model.update(
                self.encoder.transform_one(record.context, record.prompt_components),
                record.reward,
            )

    def _build_policy(
        self,
        policy: str | LinUCBPolicy | ThompsonSamplingPolicy,
        alpha: float,
    ) -> LinUCBPolicy | ThompsonSamplingPolicy:
        if isinstance(policy, (LinUCBPolicy, ThompsonSamplingPolicy)):
            return policy
        if policy == "linucb":
            return LinUCBPolicy(self.reward_model, self.encoder, alpha=alpha)
        if policy in {"thompson", "thompson_sampling"}:
            return ThompsonSamplingPolicy(self.reward_model, self.encoder)
        raise ValueError("policy must be 'linucb', 'thompson', or a policy instance.")

    def render(
        self,
        user_query: str,
        context: dict[str, Any],
        resources: list[dict[str, Any]] | None = None,
        tool_trace: list[dict[str, Any]] | None = None,
        constraints: dict[str, str | list[str]] | None = None,
        n_candidates: int | None = None,
        seed: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, Trace]:
        candidates = self.prompt_space.actions(
            constraints=constraints, n_candidates=n_candidates, seed=seed
        )
        for action in candidates:
            self.encoder.ensure_features(context, action)
        self.reward_model.ensure_dim(len(self.encoder.feature_names))

        choice = self.policy.select(context, candidates)
        action = choice.action
        self.prompt_space.validate_action(action)
        prompt = self.template.render(
            user_query=user_query,
            context=context,
            action=action,
            resources=resources,
            tool_trace=tool_trace,
        )
        interaction_id = f"int_{uuid.uuid4().hex}"
        prompt_hash = _prompt_hash(prompt)
        record = InteractionRecord(
            interaction_id=interaction_id,
            timestamp=_utc_now(),
            user_query=user_query,
            context=context,
            resources=resources or [],
            prompt_components=action,
            rendered_prompt_hash=prompt_hash,
            rendered_prompt=prompt if self.store_rendered_prompt else None,
            policy={
                "name": self.policy.name,
                "version": self.policy.version,
                "propensity": choice.propensity,
                "score": choice.score,
            },
            metadata=metadata or {},
        )
        self.storage.save_interaction(record)
        trace = Trace(
            id=interaction_id,
            action=action,
            context=context,
            prompt_hash=prompt_hash,
            policy_name=self.policy.name,
            policy_version=self.policy.version,
            propensity=choice.propensity,
        )
        return prompt, trace

    def feedback(
        self,
        trace_id: str,
        reward: float | None = None,
        feedback_type: str = "thumbs_up",
        comment: str | None = None,
        rating: float | None = None,
        copied: bool | None = None,
        regenerated: bool | None = None,
        update_policy: bool = True,
    ) -> FeedbackRecord:
        shaped_reward = reward_from_feedback(
            reward=reward,
            feedback_type=feedback_type,
            rating=rating,
            copied=copied,
            regenerated=regenerated,
        )
        record = FeedbackRecord(
            interaction_id=trace_id,
            reward=shaped_reward,
            feedback_type=feedback_type,
            comment=comment,
            rating=rating,
            copied=copied,
            regenerated=regenerated,
            timestamp=_utc_now(),
        )
        self.storage.save_feedback(record)
        if update_policy:
            interaction = self.storage.get_interaction(trace_id)
            self.encoder.ensure_features(interaction.context, interaction.prompt_components)
            self.reward_model.ensure_dim(len(self.encoder.feature_names))
            phi = self.encoder.transform_one(interaction.context, interaction.prompt_components)
            self.reward_model.update(phi, shaped_reward)
        return record

    def load_training_records(self):
        return self.storage.load_training_records()
