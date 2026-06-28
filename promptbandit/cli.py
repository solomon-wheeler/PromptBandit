from __future__ import annotations

import json
from pathlib import Path

import typer

from .reports import explain_recommendation
from .serialisation import load_model, save_model
from .storage import JSONLStorage, storage_from_uri
from .trainer import PromptBanditTrainer

app = typer.Typer(help="PromptBandit command line tools.")


@app.command()
def init() -> None:
    Path("data").mkdir(exist_ok=True)
    Path("runs").mkdir(exist_ok=True)
    typer.echo("Created data/ and runs/.")


@app.command()
def train(data: str, out: str = typer.Option("runs/promptbandit.pkl", "--out")) -> None:
    storage = JSONLStorage(data) if not data.startswith(("jsonl://", "sqlite:///")) else storage_from_uri(data)
    result = PromptBanditTrainer().train(storage.load_training_records())
    save_model(out, result)
    typer.echo(f"Saved model to {out}")
    typer.echo(json.dumps(result.metrics, indent=2))


@app.command()
def recommend(model: str, context: str) -> None:
    result = load_model(model)
    payload = json.loads(Path(context).read_text(encoding="utf-8"))
    actions = payload.get("actions")
    if not actions:
        typer.echo("Context JSON must include an 'actions' list for recommendation.")
        raise typer.Exit(1)
    choice = result.policy.select(payload.get("context", payload), actions)
    typer.echo(json.dumps(explain_recommendation(payload.get("context", payload), choice.action, result.encoder, result.reward_model), indent=2))


@app.command()
def report(model: str, top: int = typer.Option(20, "--top")) -> None:
    result = load_model(model)
    rep = result.report
    typer.echo("PromptBandit Report\n")
    typer.echo(f"Records: {int(result.metrics['n_records'])}")
    typer.echo(f"Mean reward: {result.metrics['mean_reward']:.2f}")
    typer.echo("Reward model: BayesianLinearRewardModel")
    typer.echo(f"Policy: {result.policy.__class__.__name__}\n")
    typer.echo("Top positive effects:")
    for row in rep["positive"][:top]:
        typer.echo(f"+{row['weight']:.2f} {row['feature']}")
    typer.echo("\nTop negative effects:")
    for row in rep["negative"][:top]:
        typer.echo(f"{row['weight']:.2f} {row['feature']}")


@app.command()
def export(storage: str, out: str) -> None:
    backend = storage_from_uri(storage)
    target = JSONLStorage(out)
    for interaction in backend.list_interactions():
        target.save_interaction(interaction)
        if interaction.feedback:
            from .schema import FeedbackRecord

            target.save_feedback(FeedbackRecord(**interaction.feedback))
    typer.echo(f"Exported interactions to {out}")


if __name__ == "__main__":
    app()
