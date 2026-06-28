from __future__ import annotations

from promptbandit import PromptBandit

from examples.data_insights_demo import data_insight_space, data_insight_template, detect_anomalies, metric_definition


def main() -> None:
    client = PromptBandit(data_insight_space, data_insight_template, storage="jsonl://data/online_feedback_loop.jsonl")
    prompt, trace = client.render(
        user_query="Why did revenue drop this week?",
        context={"task_type": "metric_drop_explanation", "metric": "revenue", "audience_hint": "executive", "has_anomaly": True},
        resources=[metric_definition("revenue"), detect_anomalies("weekly_revenue_001", "revenue")],
        constraints={"audience": "executive"},
        n_candidates=20,
        seed=2,
    )
    print(prompt[:120])
    client.feedback(trace.id, feedback_type="thumbs_up", copied=True)


if __name__ == "__main__":
    main()
