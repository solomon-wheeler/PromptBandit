from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .schema import FeedbackRecord, InteractionRecord, TrainingRecord


class StorageBackend(ABC):
    @abstractmethod
    def save_interaction(self, record: InteractionRecord) -> None: ...

    @abstractmethod
    def save_feedback(self, feedback: FeedbackRecord) -> None: ...

    @abstractmethod
    def get_interaction(self, interaction_id: str) -> InteractionRecord: ...

    @abstractmethod
    def load_training_records(self) -> list[TrainingRecord]: ...

    @abstractmethod
    def list_interactions(self, limit: int | None = None) -> list[InteractionRecord]: ...


def _interaction_from_dict(data: dict[str, Any]) -> InteractionRecord:
    return InteractionRecord(
        interaction_id=data["interaction_id"],
        timestamp=data["timestamp"],
        user_query=data.get("user_query", ""),
        context=data.get("context", {}),
        resources=data.get("resources", []),
        prompt_components=data.get("prompt_components", {}),
        rendered_prompt_hash=data.get("rendered_prompt_hash", ""),
        rendered_prompt=data.get("rendered_prompt"),
        policy=data.get("policy", {}),
        model_response=data.get("model_response"),
        feedback=data.get("feedback"),
        metadata=data.get("metadata"),
    )


def _feedback_from_payload(interaction_id: str, data: dict[str, Any], timestamp: str | None = None) -> FeedbackRecord:
    return FeedbackRecord(
        interaction_id=interaction_id,
        reward=float(data.get("reward", 0.0)),
        feedback_type=data.get("feedback_type", ""),
        comment=data.get("comment"),
        rating=data.get("rating"),
        copied=data.get("copied"),
        regenerated=data.get("regenerated"),
        timestamp=timestamp or data.get("timestamp"),
    )


class JSONLStorage(StorageBackend):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def _events(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))
        return events

    def _append(self, event: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, sort_keys=True, default=str) + "\n")

    def save_interaction(self, record: InteractionRecord) -> None:
        event = {"event_type": "interaction", **asdict(record)}
        self._append(event)

    def save_feedback(self, feedback: FeedbackRecord) -> None:
        payload = asdict(feedback)
        event = {
            "event_type": "feedback",
            "interaction_id": feedback.interaction_id,
            "timestamp": feedback.timestamp,
            "feedback": {k: v for k, v in payload.items() if k not in {"interaction_id", "timestamp"}},
        }
        self._append(event)

    def _load_maps(self) -> tuple[dict[str, InteractionRecord], dict[str, FeedbackRecord]]:
        interactions: dict[str, InteractionRecord] = {}
        feedback: dict[str, FeedbackRecord] = {}
        for event in self._events():
            if event.get("event_type") == "interaction":
                interactions[event["interaction_id"]] = _interaction_from_dict(event)
            elif event.get("event_type") == "feedback":
                fid = event["interaction_id"]
                feedback[fid] = _feedback_from_payload(fid, event.get("feedback", {}), event.get("timestamp"))
        for interaction_id, item in feedback.items():
            if interaction_id in interactions:
                interactions[interaction_id].feedback = asdict(item)
        return interactions, feedback

    def get_interaction(self, interaction_id: str) -> InteractionRecord:
        interactions, _ = self._load_maps()
        try:
            return interactions[interaction_id]
        except KeyError as exc:
            raise KeyError(f"Interaction '{interaction_id}' not found.") from exc

    def list_interactions(self, limit: int | None = None) -> list[InteractionRecord]:
        interactions, _ = self._load_maps()
        items = list(interactions.values())
        return items[:limit] if limit is not None else items

    def load_training_records(self) -> list[TrainingRecord]:
        interactions, feedback = self._load_maps()
        records: list[TrainingRecord] = []
        for interaction_id, fb in feedback.items():
            interaction = interactions.get(interaction_id)
            if not interaction:
                continue
            records.append(
                TrainingRecord(
                    interaction_id=interaction_id,
                    user_query=interaction.user_query,
                    context=interaction.context,
                    resources=interaction.resources,
                    prompt_components=interaction.prompt_components,
                    reward=fb.reward,
                    feedback_type=fb.feedback_type,
                    metadata=interaction.metadata,
                )
            )
        return records


class SQLiteStorage(StorageBackend):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True) if self.path.parent else None
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    interaction_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    interaction_id TEXT PRIMARY KEY,
                    timestamp TEXT,
                    payload TEXT NOT NULL
                )
                """
            )

    def save_interaction(self, record: InteractionRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO interactions VALUES (?, ?, ?)",
                (record.interaction_id, record.timestamp, json.dumps(asdict(record), sort_keys=True, default=str)),
            )

    def save_feedback(self, feedback: FeedbackRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO feedback VALUES (?, ?, ?)",
                (feedback.interaction_id, feedback.timestamp, json.dumps(asdict(feedback), sort_keys=True, default=str)),
            )

    def get_interaction(self, interaction_id: str) -> InteractionRecord:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload FROM interactions WHERE interaction_id = ?", (interaction_id,)
            ).fetchone()
            if not row:
                raise KeyError(f"Interaction '{interaction_id}' not found.")
            interaction = _interaction_from_dict(json.loads(row["payload"]))
            fb = conn.execute(
                "SELECT payload FROM feedback WHERE interaction_id = ?", (interaction_id,)
            ).fetchone()
            if fb:
                interaction.feedback = json.loads(fb["payload"])
            return interaction

    def list_interactions(self, limit: int | None = None) -> list[InteractionRecord]:
        sql = "SELECT payload FROM interactions ORDER BY timestamp"
        params: tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit,)
        with self._connect() as conn:
            return [_interaction_from_dict(json.loads(row["payload"])) for row in conn.execute(sql, params)]

    def load_training_records(self) -> list[TrainingRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT i.payload AS interaction_payload, f.payload AS feedback_payload
                FROM interactions i
                JOIN feedback f ON i.interaction_id = f.interaction_id
                ORDER BY i.timestamp
                """
            ).fetchall()
        records: list[TrainingRecord] = []
        for row in rows:
            interaction = _interaction_from_dict(json.loads(row["interaction_payload"]))
            fb = json.loads(row["feedback_payload"])
            records.append(
                TrainingRecord(
                    interaction_id=interaction.interaction_id,
                    user_query=interaction.user_query,
                    context=interaction.context,
                    resources=interaction.resources,
                    prompt_components=interaction.prompt_components,
                    reward=float(fb["reward"]),
                    feedback_type=fb["feedback_type"],
                    metadata=interaction.metadata,
                )
            )
        return records


def storage_from_uri(uri: str | StorageBackend) -> StorageBackend:
    if isinstance(uri, StorageBackend):
        return uri
    if uri.startswith("jsonl://"):
        return JSONLStorage(uri.removeprefix("jsonl://"))
    if uri.startswith("sqlite:///"):
        return SQLiteStorage(uri.removeprefix("sqlite:///"))
    raise ValueError("Storage URI must start with jsonl:// or sqlite:///")
