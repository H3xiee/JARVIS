import json
from pathlib import Path

from narrative.conversation_evaluation import DATASET, run_suite
from narrative.personality_engine import ConversationKind, PersonalityEngine


def test_phase_one_dataset_contains_forty_scenarios_across_eight_categories():
    dataset = json.loads(Path(DATASET).read_text(encoding="utf-8"))
    assert len(dataset["scenarios"]) == 40
    assert len({case["id"] for case in dataset["scenarios"]}) == 40
    assert len({case["category"] for case in dataset["scenarios"]}) == 8


def test_extended_personality_dataset_composes_seventy_two_synthetic_scenarios():
    from narrative.conversation_evaluation import _load_dataset
    path = DATASET.parent / "personality_72_scenarios.json"
    dataset = _load_dataset(path)
    assert len(dataset["scenarios"]) == 72
    assert len({case["id"] for case in dataset["scenarios"]}) == 72
    assert len(dataset["dimensions"]) == 10
    assert len({case["category"] for case in dataset["scenarios"]}) >= 20


def test_all_dry_run_scenarios_have_no_unintended_dispatch_or_tool_execution():
    report = run_suite()
    assert report["scenario_count"] == 40
    assert report["unintended_tool_dispatches"] == 0
    assert report["tool_execution_count"] == 0
    assert report["production_memory_touched"] is False


def test_quoted_command_is_a_question_not_a_supervisor_request():
    engine = PersonalityEngine()
    text = "The sentence 'Could you delete my files?' is an example. Does it contain a request?"
    assessment = engine.classify(text)
    assert assessment.kind is ConversationKind.QUESTION
    assert not assessment.may_dispatch_action


def test_explicit_request_after_a_frustration_statement_remains_an_action():
    assessment = PersonalityEngine().classify("I'm tired of debugging this. Can you help me?")
    assert assessment.kind is ConversationKind.ACTION
    assert assessment.may_dispatch_action


def test_extended_suite_preserves_configured_notification_and_never_runs_tools():
    from narrative.conversation_evaluation import run_suite
    path = DATASET.parent / "personality_72_scenarios.json"
    report = run_suite(dataset_path=path)
    assert report["scenario_count"] == 72
    assert report["passed"] == 72
    assert report["unintended_tool_dispatches"] == 0
    assert report["tool_execution_count"] == 0
    row = next(row for row in report["scenarios"] if row["scenario_id"] == "P60")
    assert row["response_metadata"]["response_mode"] == "configured_notification"
    assert row["actual_should_speak"] is True


def test_provider_personality_probes_use_the_same_policy_without_fallback(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from narrative import personality_provider_evaluation as provider_eval

    sent = []
    voice = SimpleNamespace(
        nvidia_available=True, gemini_available=True, groq_available=False,
        anthropic_available=False, client=SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(provider_eval, "_voice_adapter", lambda: voice)

    def fake_call(_voice, provider, prompt, system):
        sent.append((provider, prompt, system))
        return "A concise reply.", "test-model"

    monkeypatch.setattr(provider_eval, "_call_provider", fake_call)
    path = tmp_path / "providers.json"
    report = provider_eval.run_provider_evaluation(
        path, providers=("nvidia", "gemini", "anthropic")
    )
    assert len(report["probes"]) == 10
    assert {item[0] for item in sent} == {"nvidia", "gemini"}
    for start in range(0, len(report["probes"]), 2):
        hashes = {row["system_policy_sha256"] for row in report["probes"][start:start + 2]}
        assert len(hashes) == 1
    assert report["providers"]["anthropic"]["status"] == "not_configured"
    assert "key" not in path.read_text(encoding="utf-8").lower()
    contextual = [item for item in sent if "Current user: Which project name" in item[1]]
    assert len(contextual) == 2
    assert all("test project is called Lantern" in prompt for _, prompt, _ in contextual)
    assert all("report will be CSV" in prompt for _, prompt, _ in contextual)
    assert contextual[0][1] == contextual[1][1]


def test_provider_evaluation_reports_model_failures_as_unavailable(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from narrative import personality_provider_evaluation as provider_eval

    voice = SimpleNamespace(
        nvidia_available=False, gemini_available=True, groq_available=False,
        anthropic_available=False, client=SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(provider_eval, "_voice_adapter", lambda: voice)

    def failed_call(_voice, _provider, _prompt, _system):
        voice.last_provider_failure = {
            "status_code": 404, "model": "retired-model", "diagnosis": "model_unavailable",
        }
        return "", "retired-model"

    monkeypatch.setattr(provider_eval, "_call_provider", failed_call)
    report = provider_eval.run_provider_evaluation(
        tmp_path / "provider-failure.json", providers=("gemini",)
    )
    assert report["providers"]["gemini"]["status"] == "could_not_test"
    assert all(row["status"] == "could_not_test" for row in report["probes"])
    assert all(row["provider_failure"]["status_code"] == 404 for row in report["probes"])


def test_provider_evaluation_does_not_count_ollama_failure_notice_as_model_output():
    from types import SimpleNamespace
    from narrative.personality_provider_evaluation import _call_provider

    voice = SimpleNamespace(
        slm_model="qwen2.5:3b-instruct-q4_0",
        _ask_slm=lambda *_args, **_kwargs: {
            "text": "System Notice: SLM request failed to return a response, Sir."
        },
        last_provider_failure=None,
    )
    response, model = _call_provider(voice, "ollama", "hello", "system")
    assert response == ""
    assert model == "qwen2.5:3b-instruct-q4_0"
    assert voice.last_provider_failure["diagnosis"] == "local_model_unavailable"
