from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from promptbandit import PromptBandit, PromptBanditTrainer, PromptSpace, PromptTemplate, Slot


data_insight_space = PromptSpace(
    [
        Slot("audience", ["executive", "analyst", "non_technical"]),
        Slot("insight_style", ["summary_first", "evidence_first", "narrative", "qa_style"]),
        Slot("depth", ["concise", "balanced", "detailed"]),
        Slot("focus", ["trend", "anomaly", "drivers", "recommendation"]),
        Slot("uncertainty", ["hide_minor_caveats", "state_key_caveats", "show_confidence"]),
        Slot("evidence", ["tool_grounded", "data_table_grounded", "plain_language"]),
        Slot("next_step", ["none", "suggest_investigation", "suggest_business_action"]),
    ]
)


data_insight_template = PromptTemplate(
    system="You are a data insights assistant.",
    instructions={
        "audience": {
            "executive": "Write for an executive. Lead with business impact.",
            "analyst": "Write for an analyst. Include evidence and caveats.",
            "non_technical": "Write for a non-technical user. Avoid jargon.",
        },
        "insight_style": {
            "summary_first": "Start with the main conclusion.",
            "evidence_first": "Start with the strongest supporting evidence.",
            "narrative": "Explain the insight as a short narrative.",
            "qa_style": "Use a concise question-and-answer format.",
        },
        "depth": {
            "concise": "Keep the answer short.",
            "balanced": "Give enough detail to explain the point clearly.",
            "detailed": "Give a thorough explanation.",
        },
        "focus": {
            "trend": "Focus on the trend over time.",
            "anomaly": "Focus on unusual changes or outliers.",
            "drivers": "Focus on likely drivers of the change.",
            "recommendation": "Focus on what the user should do next.",
        },
        "uncertainty": {
            "hide_minor_caveats": "Do not include minor caveats unless important.",
            "state_key_caveats": "State only the most important caveats.",
            "show_confidence": "Include confidence and uncertainty where relevant.",
        },
        "evidence": {
            "tool_grounded": "Ground claims in tool outputs.",
            "data_table_grounded": "Use table-level evidence where available.",
            "plain_language": "Translate evidence into plain language.",
        },
        "next_step": {
            "none": "Do not add a next step unless asked.",
            "suggest_investigation": "Suggest the next investigation step.",
            "suggest_business_action": "Suggest the next business action.",
        },
    },
    user_template="User question:\n{user_query}\n\nContext:\n{context}\n\nResources:\n{resources}\n\nReturn the insight.",
)


SCENARIOS = [
    ("Why did revenue drop this week?", "weekly_revenue_001", "revenue", "metric_drop_explanation", True),
    ("Why did churn increase this month?", "monthly_churn_002", "churn_rate", "metric_change_explanation", True),
    ("Why did conversion fall after the release?", "conversion_release_003", "conversion_rate", "release_regression", True),
    ("Why did support tickets spike?", "support_tickets_004", "support_tickets", "anomaly_explanation", True),
    ("Why did spend rise without revenue growth?", "marketing_efficiency_005", "revenue", "driver_analysis", False),
    ("Is the A/B test result conclusive?", "ab_test_006", "conversion_rate", "ab_test_summary", False),
    ("Why did margin fall in one region?", "regional_margin_007", "gross_margin", "segment_explanation", True),
    ("Why is engagement flat?", "engagement_008", "engagement", "trend_summary", False),
    ("Why did forecast accuracy worsen?", "forecast_accuracy_009", "forecast_accuracy", "forecast_explanation", False),
    ("Why did refunds increase after pricing changed?", "refunds_pricing_010", "refund_rate", "anomaly_explanation", True),
]


def data_profile(dataset_id: str) -> dict:
    return {"name": "data.profile", "content": f"{dataset_id} contains weekly KPI rows, segments, and recent period comparisons."}


def metric_definition(metric_name: str) -> dict:
    definitions = {
        "revenue": "Revenue is net revenue after refunds, excluding VAT.",
        "conversion_rate": "Conversion rate is sessions that completed purchase divided by sessions.",
        "churn_rate": "Churn rate is active subscribers who cancelled during the period.",
        "gross_margin": "Gross margin is revenue minus COGS divided by revenue.",
    }
    return {"name": "data.metric_definition", "content": definitions.get(metric_name, f"{metric_name} is a tracked business metric.")}


def detect_anomalies(dataset_id: str, metric: str) -> dict:
    return {"name": "data.detect_anomalies", "content": f"{metric} has a notable recent movement in {dataset_id}; the largest visible segment explains most of the change."}


def segment_breakdown(dataset_id: str, metric: str) -> dict:
    return {"name": "data.segment_breakdown", "content": f"For {metric}, one segment moved sharply while two baseline segments were flat in {dataset_id}."}


def correlate_metrics(dataset_id: str, target_metric: str) -> dict:
    return {"name": "data.correlate_metrics", "content": f"{target_metric} movement correlates most with paid acquisition, refunds, or release timing depending on scenario."}


def generate_chart_summary(dataset_id: str, chart_id: str) -> dict:
    return {"name": "data.chart_summary", "content": f"Chart {chart_id} for {dataset_id} shows a recent deviation from the prior baseline."}


def read_resource(resource_id: str) -> dict:
    return {"name": "resources.read", "content": f"Resource {resource_id} provides product, metric, or dashboard context."}


def _ideal_action(audience: str, task_type: str, has_anomaly: bool) -> dict[str, str]:
    if audience == "executive":
        return {
            "audience": audience,
            "insight_style": "summary_first",
            "depth": "concise",
            "focus": "drivers" if has_anomaly else "recommendation",
            "uncertainty": "state_key_caveats",
            "evidence": "tool_grounded",
            "next_step": "suggest_business_action",
        }
    if audience == "analyst":
        return {
            "audience": audience,
            "insight_style": "evidence_first",
            "depth": "detailed" if task_type in {"ab_test_summary", "forecast_explanation"} else "balanced",
            "focus": "anomaly" if has_anomaly else "trend",
            "uncertainty": "show_confidence",
            "evidence": "data_table_grounded",
            "next_step": "suggest_investigation",
        }
    return {
        "audience": audience,
        "insight_style": "narrative",
        "depth": "balanced",
        "focus": "drivers" if has_anomaly else "trend",
        "uncertainty": "state_key_caveats",
        "evidence": "plain_language",
        "next_step": "suggest_investigation",
    }


def _score(context: dict[str, Any], action: dict[str, str]) -> float:
    ideal = _ideal_action(context["audience_hint"], context["task_type"], context["has_anomaly"])
    score = 0.15 + 0.11 * sum(action[k] == v for k, v in ideal.items())
    if context["has_anomaly"] and action["focus"] in {"drivers", "anomaly"}:
        score += 0.08
    if context["task_type"] in {"ab_test_summary", "forecast_explanation"} and action["uncertainty"] == "show_confidence":
        score += 0.1
    if context["audience_hint"] == "executive" and action["depth"] == "detailed":
        score -= 0.2
    if context["audience_hint"] == "non_technical" and action["evidence"] == "data_table_grounded":
        score -= 0.15
    return max(0.0, min(1.0, score))


def generate_synthetic_feedback(path: str | Path = "data/data_insight_feedback.jsonl", n: int = 90, seed: int = 7) -> Path:
    rng = random.Random(seed)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    actions = data_insight_space.actions()
    for i in range(n):
        user_query, dataset_id, metric, task_type, has_anomaly = SCENARIOS[i % len(SCENARIOS)]
        audience = ["executive", "analyst", "non_technical"][i % 3]
        context = {
            "task_type": task_type,
            "dataset_id": dataset_id,
            "metric": metric,
            "audience_hint": audience,
            "has_anomaly": has_anomaly,
            "chart_type": "line_chart",
            "business_domain": "subscription_ecommerce",
        }
        action = _ideal_action(audience, task_type, has_anomaly) if i % 4 else rng.choice(actions)
        resources = [
            metric_definition(metric),
            detect_anomalies(dataset_id, metric),
            segment_breakdown(dataset_id, metric),
        ]
        reward = round(_score(context, action), 2)
        feedback_type = "thumbs_up" if reward >= 0.65 else "thumbs_down"
        interaction_id = f"di_{i + 1:04d}"
        prompt_hash = "sha256:" + hashlib.sha256(json.dumps(action, sort_keys=True).encode()).hexdigest()
        lines.append(json.dumps({
            "event_type": "interaction",
            "interaction_id": interaction_id,
            "timestamp": f"2026-06-28T15:{20 + (i % 30):02d}:00Z",
            "user_query": user_query,
            "context": context,
            "resources": resources,
            "prompt_components": action,
            "rendered_prompt_hash": prompt_hash,
            "rendered_prompt": None,
            "policy": {"name": "epsilon_greedy_seed", "version": "policy_seed", "propensity": 0.08},
            "model_response": "Synthetic response grounded in fake deterministic tools.",
            "metadata": {"model": "fake-llm-v1"},
        }, sort_keys=True))
        lines.append(json.dumps({
            "event_type": "feedback",
            "interaction_id": interaction_id,
            "timestamp": f"2026-06-28T15:{21 + (i % 30):02d}:00Z",
            "feedback": {
                "feedback_type": feedback_type,
                "reward": reward,
                "rating": max(1, round(reward * 5)),
                "comment": "Synthetic preference signal.",
                "copied": reward >= 0.75,
                "regenerated": reward < 0.4,
            },
        }, sort_keys=True))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def main() -> None:
    data_path = generate_synthetic_feedback()
    trainer = PromptBanditTrainer(prompt_space=data_insight_space)
    result = trainer.train_from_storage(f"jsonl://{data_path}")
    client = PromptBandit(
        prompt_space=data_insight_space,
        template=data_insight_template,
        storage="jsonl://data/data_insights_online.jsonl",
    )
    prompt, trace = client.render(
        user_query="Why did revenue drop this week?",
        context={
            "task_type": "metric_drop_explanation",
            "metric": "revenue",
            "audience_hint": "executive",
            "has_anomaly": True,
            "dataset_type": "weekly_kpi",
        },
        resources=[metric_definition("revenue"), detect_anomalies("weekly_revenue_001", "revenue")],
        constraints={"audience": "executive"},
        n_candidates=30,
        seed=1,
    )
    print(prompt.splitlines()[0])
    print(trace.action)
    print(result.metrics)


if __name__ == "__main__":
    main()
