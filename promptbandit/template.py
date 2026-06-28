from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


def _format_value(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, sort_keys=True, default=str)


@dataclass
class PromptTemplate:
    system: str
    instructions: dict[str, dict[str, str]]
    user_template: str

    def render(
        self,
        user_query: str,
        context: dict,
        action: dict[str, str],
        resources: list[dict] | None = None,
        tool_trace: list[dict] | None = None,
    ) -> str:
        selected: list[str] = []
        for slot, value in action.items():
            try:
                selected.append(self.instructions[slot][value])
            except KeyError as exc:
                raise ValueError(
                    f"No instruction configured for slot '{slot}' value '{value}'."
                ) from exc

        body = self.user_template.format(
            user_query=user_query,
            context=_format_value(context),
            resources=_format_value(resources or []),
            tool_trace=_format_value(tool_trace or []),
        )

        parts = [
            "System:",
            self.system.strip(),
            "",
            "Selected prompt instructions:",
            *[f"- {instruction}" for instruction in selected],
            "",
            body.strip(),
        ]
        if tool_trace:
            parts.extend(["", "Tool trace:", _format_value(tool_trace)])
        parts.extend(["", "Answer:"])
        return "\n".join(parts)
