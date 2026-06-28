import numpy as np
import pytest

from promptbandit import (
    FeatureEncoder,
    LinUCBPolicy,
    PromptBandit,
    PromptBanditTrainer,
    PromptSpace,
    PromptTemplate,
    Slot,
    ThompsonSamplingPolicy,
)
from promptbandit.rewards import BayesianLinearRewardModel, reward_from_feedback
from promptbandit.schema import FeedbackRecord, InteractionRecord, TrainingRecord
from promptbandit.storage import JSONLStorage, SQLiteStorage


def small_space():
    return PromptSpace([Slot("depth", ["short", "medium", "long"]), Slot("style", ["direct", "friendly"])])


def small_template():
    return PromptTemplate(
        system="You are a helpful assistant.",
        instructions={
            "depth": {
                "short": "Keep it very short.",
                "medium": "Give a moderate explanation.",
                "long": "Give a detailed explanation.",
            },
            "style": {"direct": "Be direct.", "friendly": "Use a warm friendly tone."},
        },
        user_template="{user_query}\n{context}\n{resources}",
    )


def interaction():
    return InteractionRecord(
        interaction_id="x1",
        timestamp="2026-06-28T00:00:00Z",
        user_query="Q",
        context={"audience_hint": "executive"},
        resources=[],
        prompt_components={"depth": "short", "style": "direct"},
        rendered_prompt_hash="sha256:x",
        rendered_prompt=None,
        policy={"name": "linucb"},
    )


def test_slots_actions_constraints_and_validation():
    space = small_space()
    assert space.size() == 6
    assert len(space.actions()) == 6
    assert space.actions({"depth": ["short", "medium"], "style": "direct"}) == [
        {"depth": "short", "style": "direct"},
        {"depth": "medium", "style": "direct"},
    ]
    assert len(space.actions(n_candidates=2, seed=1)) == 2
    with pytest.raises(ValueError, match="invalid"):
        space.validate_action({"depth": "tiny", "style": "direct"})


def test_template_renders_selected_instructions():
    prompt = small_template().render(
        "Explain revenue.",
        {"audience": "exec"},
        {"depth": "short", "style": "direct"},
        resources=[{"name": "metric", "content": "Revenue after refunds."}],
    )
    assert "Keep it very short." in prompt
    assert "Be direct." in prompt
    assert "Explain revenue." in prompt
    assert "Answer:" in prompt


def test_jsonl_and_sqlite_storage_join_feedback(tmp_path):
    for storage in [JSONLStorage(tmp_path / "events.jsonl"), SQLiteStorage(tmp_path / "events.db")]:
        storage.save_interaction(interaction())
        storage.save_feedback(FeedbackRecord("x1", 1.0, "thumbs_up"))
        assert storage.get_interaction("x1").feedback["reward"] == 1.0
        records = storage.load_training_records()
        assert len(records) == 1
        assert records[0].prompt_components["depth"] == "short"


def test_feature_encoder_creates_component_context_and_interaction_features():
    record = TrainingRecord(
        "x",
        "Q",
        {"audience_hint": "executive"},
        [],
        {"depth": "short", "style": "direct"},
        1.0,
        "thumbs_up",
    )
    encoder = FeatureEncoder(small_space()).fit([record])
    assert "component.depth=short" in encoder.feature_names
    assert "context.audience_hint=executive" in encoder.feature_names
    assert "interaction.context.audience_hint=executive__component.depth=short" in encoder.feature_names
    assert encoder.transform([record]).shape == (1, len(encoder.feature_names))


def test_reward_model_fit_update_and_shaping():
    X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    y = np.array([0.0, 1.0, 1.0])
    model = BayesianLinearRewardModel(2, lambda_=0.1).fit(X, y)
    assert model.predict(np.array([[1.0, 1.0]]))[0] > model.predict(np.array([[1.0, 0.0]]))[0]
    before = model.theta.copy()
    model.update(np.array([1.0, 0.0]), 1.0)
    assert not np.allclose(before, model.theta)
    assert reward_from_feedback(feedback_type="thumbs_up", copied=True) == 1.0
    assert reward_from_feedback(feedback_type="thumbs_down", regenerated=True) == 0.0


def test_policies_select_valid_actions():
    space = small_space()
    encoder = FeatureEncoder(space)
    context = {"audience_hint": "executive"}
    candidates = space.actions()
    for action in candidates:
        encoder.ensure_features(context, action)
    model = BayesianLinearRewardModel(len(encoder.feature_names))
    assert LinUCBPolicy(model, encoder).select(context, candidates).action in candidates
    assert ThompsonSamplingPolicy(model, encoder, seed=1).select(context, candidates).action in candidates


def test_client_render_feedback_and_online_update(tmp_path):
    client = PromptBandit(small_space(), small_template(), storage=f"jsonl://{tmp_path / 'events.jsonl'}")
    prompt, trace = client.render(
        "Explain revenue.",
        {"audience_hint": "executive"},
        constraints={"depth": ["short", "medium"]},
    )
    assert "Explain revenue." in prompt
    assert trace.action["depth"] in {"short", "medium"}
    before = client.reward_model.theta.copy()
    client.feedback(trace.id, feedback_type="thumbs_up")
    assert client.storage.get_interaction(trace.id).feedback["feedback_type"] == "thumbs_up"
    assert not np.allclose(before, client.reward_model.theta[: len(before)])


def test_offline_trainer_returns_policy_and_report():
    records = [
        TrainingRecord("1", "Q", {"audience_hint": "executive"}, [], {"depth": "short", "style": "direct"}, 1.0, "thumbs_up"),
        TrainingRecord("2", "Q", {"audience_hint": "executive"}, [], {"depth": "long", "style": "friendly"}, 0.0, "thumbs_down"),
    ]
    result = PromptBanditTrainer(prompt_space=small_space()).train(records)
    assert result.metrics["n_records"] == 2
    assert result.policy.name == "linucb"
    assert result.report["positive"]
