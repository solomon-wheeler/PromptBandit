from __future__ import annotations

from promptbandit import PromptBanditTrainer
from promptbandit.serialisation import save_model

from examples.data_insights_demo import data_insight_space, generate_synthetic_feedback


def main() -> None:
    path = generate_synthetic_feedback()
    result = PromptBanditTrainer(prompt_space=data_insight_space).train_from_storage(f"jsonl://{path}")
    save_model("runs/data_insights.pkl", result)
    print(result.metrics)


if __name__ == "__main__":
    main()
