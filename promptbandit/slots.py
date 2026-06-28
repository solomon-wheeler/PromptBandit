from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass


@dataclass
class Slot:
    name: str
    values: list[str]
    descriptions: dict[str, str] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Slot name cannot be empty.")
        if not self.values:
            raise ValueError(f"Slot '{self.name}' must define at least one value.")
        if len(set(self.values)) != len(self.values):
            raise ValueError(f"Slot '{self.name}' contains duplicate values.")
        if self.descriptions:
            unknown = set(self.descriptions) - set(self.values)
            if unknown:
                raise ValueError(
                    f"Slot '{self.name}' has descriptions for unknown values: {sorted(unknown)}"
                )


@dataclass
class PromptSpace:
    slots: list[Slot]

    def __post_init__(self) -> None:
        names = [slot.name for slot in self.slots]
        if len(set(names)) != len(names):
            raise ValueError("PromptSpace slot names must be unique.")
        if not self.slots:
            raise ValueError("PromptSpace must contain at least one slot.")

    @property
    def slot_names(self) -> list[str]:
        return [slot.name for slot in self.slots]

    def size(self) -> int:
        return math.prod(len(slot.values) for slot in self.slots)

    def _allowed_values(
        self, constraints: dict[str, str | list[str]] | None = None
    ) -> list[list[str]]:
        constraints = constraints or {}
        known = {slot.name: slot for slot in self.slots}
        unknown = set(constraints) - set(known)
        if unknown:
            raise ValueError(f"Constraints reference unknown slots: {sorted(unknown)}")

        allowed: list[list[str]] = []
        for slot in self.slots:
            raw = constraints.get(slot.name, slot.values)
            values = [raw] if isinstance(raw, str) else list(raw)
            invalid = set(values) - set(slot.values)
            if invalid:
                raise ValueError(
                    f"Constraint for slot '{slot.name}' has invalid values: {sorted(invalid)}"
                )
            if not values:
                raise ValueError(f"Constraint for slot '{slot.name}' cannot be empty.")
            allowed.append(values)
        return allowed

    def actions(
        self,
        constraints: dict[str, str | list[str]] | None = None,
        n_candidates: int | None = None,
        seed: int | None = None,
    ) -> list[dict[str, str]]:
        allowed = self._allowed_values(constraints)
        names = self.slot_names

        def build(combo: tuple[str, ...]) -> dict[str, str]:
            return dict(zip(names, combo, strict=True))

        total = math.prod(len(values) for values in allowed)
        if n_candidates is None or n_candidates >= total:
            return [build(combo) for combo in itertools.product(*allowed)]
        if n_candidates <= 0:
            raise ValueError("n_candidates must be positive when provided.")

        rng = random.Random(seed)
        seen: set[tuple[str, ...]] = set()
        while len(seen) < n_candidates:
            seen.add(tuple(rng.choice(values) for values in allowed))
        return [build(combo) for combo in sorted(seen)]

    def validate_action(self, action: dict[str, str]) -> None:
        expected = set(self.slot_names)
        actual = set(action)
        missing = expected - actual
        unknown = actual - expected
        if missing:
            raise ValueError(f"Action is missing slots: {sorted(missing)}")
        if unknown:
            raise ValueError(f"Action contains unknown slots: {sorted(unknown)}")
        values_by_slot = {slot.name: set(slot.values) for slot in self.slots}
        for name, value in action.items():
            if value not in values_by_slot[name]:
                valid = sorted(values_by_slot[name])
                raise ValueError(
                    f"Action value '{value}' is invalid for slot '{name}'. Valid values: {valid}"
                )
