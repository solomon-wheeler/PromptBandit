from examples.agent_prompt_demo import generate_agent_feedback, main as agent_main
from examples.data_insights_demo import generate_synthetic_feedback, main as data_main
from examples.simple_thumbs_demo import build_client


def test_simple_thumbs_demo_runs(tmp_path):
    client = build_client(f"jsonl://{tmp_path / 'simple.jsonl'}")
    prompt, trace = client.render("Explain why revenue dropped.", {"audience_hint": "executive"})
    client.feedback(trace.id, feedback_type="thumbs_up")
    assert "Explain why revenue dropped." in prompt


def test_data_and_agent_generators_run(tmp_path):
    data_path = generate_synthetic_feedback(tmp_path / "di.jsonl", n=80)
    agent_path = generate_agent_feedback(tmp_path / "agent.jsonl", n=10)
    assert len(data_path.read_text(encoding="utf-8").splitlines()) == 160
    assert len(agent_path.read_text(encoding="utf-8").splitlines()) == 20


def test_demo_mains_run(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    data_main()
    agent_main()
