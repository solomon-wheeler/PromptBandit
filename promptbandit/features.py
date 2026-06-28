from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .schema import TrainingRecord
from .slots import PromptSpace


def _flatten(prefix: str, value: Any) -> list[str]:
    if value is None:
        return [f"{prefix}=None"]
    if isinstance(value, (str, int, float, bool)):
        return [f"{prefix}={value}"]
    if isinstance(value, dict):
        features: list[str] = []
        for key in sorted(value):
            features.extend(_flatten(f"{prefix}.{key}", value[key]))
        return features
    if isinstance(value, (list, tuple, set)):
        values = sorted(value) if isinstance(value, set) else list(value)
        if not values:
            return [f"{prefix}=[]"]
        features: list[str] = [f"{prefix}.len={len(values)}"]
        for item in values:
            if isinstance(item, (str, int, float, bool)):
                features.append(f"{prefix}.contains={item}")
        return features
    return [f"{prefix}={str(value)}"]


@dataclass
class FeatureEncoder:
    prompt_space: PromptSpace | None = None
    include_context: bool = True
    include_components: bool = True
    include_interactions: bool = True
    feature_names: list[str] = field(default_factory=lambda: ["bias"])
    _index: dict[str, int] = field(default_factory=lambda: {"bias": 0})

    def __post_init__(self) -> None:
        if self.prompt_space:
            for slot in self.prompt_space.slots:
                for value in slot.values:
                    self._add(f"component.{slot.name}={value}")

    def _add(self, name: str) -> None:
        if name not in self._index:
            self._index[name] = len(self.feature_names)
            self.feature_names.append(name)

    def feature_names_for(self, context: dict[str, Any], action: dict[str, str]) -> list[str]:
        names = ["bias"]
        component_names = [f"component.{slot}={value}" for slot, value in sorted(action.items())]
        context_names = _flatten("context", context)
        if self.include_components:
            names.extend(component_names)
        if self.include_context:
            names.extend(context_names)
        if self.include_interactions:
            for context_name in context_names:
                for component_name in component_names:
                    names.append(f"interaction.{context_name}__{component_name}")
        return names

    def ensure_features(self, context: dict[str, Any], action: dict[str, str]) -> None:
        for name in self.feature_names_for(context, action):
            self._add(name)

    def fit(self, records: list[TrainingRecord]) -> "FeatureEncoder":
        for record in records:
            self.ensure_features(record.context, record.prompt_components)
        return self

    def transform_one(self, context: dict[str, Any], action: dict[str, str]) -> np.ndarray:
        x = np.zeros(len(self.feature_names), dtype=float)
        for name in self.feature_names_for(context, action):
            idx = self._index.get(name)
            if idx is not None:
                x[idx] = 1.0
        return x

    def transform(self, records: list[TrainingRecord]) -> np.ndarray:
        return np.vstack(
            [self.transform_one(record.context, record.prompt_components) for record in records]
        ) if records else np.zeros((0, len(self.feature_names)))

    def fit_transform(self, records: list[TrainingRecord]) -> np.ndarray:
        self.fit(records)
        return self.transform(records)
