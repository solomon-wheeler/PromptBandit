from __future__ import annotations

from pathlib import Path

from promptbandit import PromptBandit, PromptSpace, PromptTemplate, Slot


def build_client(path: str = "jsonl://simple_feedback.jsonl") -> PromptBandit:
    space = PromptSpace(
        [
            Slot("depth", ["short", "medium", "long"]),
            Slot("style", ["direct", "friendly"]),
        ]
    )
    template = PromptTemplate(
        system="You are a helpful assistant.",
        instructions={
            "depth": {
                "short": "Keep it very short.",
                "medium": "Give a moderate explanation.",
                "long": "Give a detailed explanation.",
            },
            "style": {
                "direct": "Be direct.",
                "friendly": "Use a warm friendly tone.",
            },
        },
        user_template="{user_query}",
    )
    return PromptBandit(prompt_space=space, template=template, storage=path)


def main() -> None:
    target = Path("simple_feedback.jsonl")
    if target.exists():
        target.unlink()
    client = build_client()
    prompt, trace = client.render(
        user_query="Explain why revenue dropped.",
        context={"audience_hint": "executive"},
    )
    print(prompt)
    client.feedback(trace.id, feedback_type="thumbs_up")


if __name__ == "__main__":
    main()
