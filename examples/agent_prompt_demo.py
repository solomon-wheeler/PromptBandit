from __future__ import annotations

import json
from pathlib import Path

from promptbandit import PromptBanditTrainer, PromptSpace, PromptTemplate, Slot


agent_space = PromptSpace(
    [
        Slot("tool_strategy", ["minimal_tools", "broad_investigation", "evidence_before_answer"]),
        Slot("reasoning_style", ["direct", "hypothesis_driven", "stepwise"]),
        Slot("resource_priority", ["prefer_metric_docs", "prefer_recent_tool_outputs", "balance_resources_and_tools"]),
        Slot("clarification", ["ask_if_ambiguous", "proceed_with_assumptions"]),
        Slot("final_answer_style", ["executive_summary", "debug_report", "action_plan"]),
        Slot("error_handling", ["silent_recover", "explain_tool_failures"]),
    ]
)


agent_template = PromptTemplate(
    system="You configure a data investigation agent.",
    instructions={
        "tool_strategy": {
            "minimal_tools": "Use only essential tools.",
            "broad_investigation": "Inspect multiple plausible causes.",
            "evidence_before_answer": "Gather evidence before finalising.",
        },
        "reasoning_style": {
            "direct": "Reason directly from the strongest evidence.",
            "hypothesis_driven": "Test likely hypotheses against evidence.",
            "stepwise": "Use a stepwise investigation plan.",
        },
        "resource_priority": {
            "prefer_metric_docs": "Prioritise metric definitions.",
            "prefer_recent_tool_outputs": "Prioritise recent tool outputs.",
            "balance_resources_and_tools": "Balance resources and tool outputs.",
        },
        "clarification": {
            "ask_if_ambiguous": "Ask for clarification when the request is ambiguous.",
            "proceed_with_assumptions": "Proceed with stated assumptions when ambiguity is low.",
        },
        "final_answer_style": {
            "executive_summary": "End with an executive summary.",
            "debug_report": "End with a debug report.",
            "action_plan": "End with an action plan.",
        },
        "error_handling": {
            "silent_recover": "Recover silently from minor tool failures.",
            "explain_tool_failures": "Explain material tool failures.",
        },
    },
    user_template="{user_query}\n\nContext:\n{context}\n\nResources:\n{resources}",
)


def generate_agent_feedback(path: str | Path = "data/agent_prompt_feedback.jsonl", n: int = 48) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    good = {
        "tool_strategy": "evidence_before_answer",
        "reasoning_style": "hypothesis_driven",
        "resource_priority": "prefer_recent_tool_outputs",
        "clarification": "proceed_with_assumptions",
        "final_answer_style": "action_plan",
        "error_handling": "explain_tool_failures",
    }
    bad = {
        "tool_strategy": "minimal_tools",
        "reasoning_style": "direct",
        "resource_priority": "prefer_metric_docs",
        "clarification": "ask_if_ambiguous",
        "final_answer_style": "executive_summary",
        "error_handling": "silent_recover",
    }
    for i in range(n):
        action = good if i % 2 == 0 else bad
        reward = 0.9 if i % 2 == 0 else 0.25
        interaction_id = f"ag_{i + 1:04d}"
        context = {
            "task_intent": "investigate_dashboard_regression",
            "available_tools": ["metric_docs", "release_log", "segment_breakdown"],
            "need_for_citations": True,
            "conversation_stage": "initial",
        }
        lines.append(json.dumps({
            "event_type": "interaction",
            "interaction_id": interaction_id,
            "timestamp": "2026-06-28T16:00:00Z",
            "user_query": "Investigate why the dashboard says conversion dropped after the release.",
            "context": context,
            "resources": [{"name": "fake_trace", "content": "release and segment tools completed"}],
            "prompt_components": action,
            "rendered_prompt_hash": f"sha256:agent-{i}",
            "rendered_prompt": None,
            "policy": {"name": "epsilon_greedy_seed", "version": "policy_seed", "propensity": 0.1},
            "model_response": "Synthetic agent plan.",
            "metadata": {"agent": "fake-agent-v1"},
        }, sort_keys=True))
        lines.append(json.dumps({
            "event_type": "feedback",
            "interaction_id": interaction_id,
            "timestamp": "2026-06-28T16:01:00Z",
            "feedback": {"feedback_type": "thumbs_up" if reward > 0.5 else "thumbs_down", "reward": reward},
        }, sort_keys=True))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def main() -> None:
    path = generate_agent_feedback()
    result = PromptBanditTrainer(prompt_space=agent_space).train_from_storage(f"jsonl://{path}")
    print(result.metrics)


if __name__ == "__main__":
    main()
