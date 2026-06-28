from __future__ import annotations

import pickle
from pathlib import Path

from .trainer import TrainingResult


def save_model(path: str, trainer_result: TrainingResult) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as f:
        pickle.dump(trainer_result, f)


def load_model(path: str) -> TrainingResult:
    with Path(path).open("rb") as f:
        return pickle.load(f)
