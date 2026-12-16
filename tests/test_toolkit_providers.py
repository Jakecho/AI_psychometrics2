"""Offline checks for the public AIG SME Toolkit entry point."""
import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest
import AIG_SME_Toolkit_v2 as toolkit


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    def blocked(*args, **kwargs):
        raise AssertionError("No network access in tests")
    monkeypatch.setattr("socket.socket.connect", blocked)


def test_provider_switch_keeps_independent_settings_and_clears_keys():
    app = AppTest.from_file(str(Path(toolkit.__file__)), default_timeout=18).run()
    assert not app.exception
    assert len(app.text_input) == 2 and all(w.proto.type == 1 for w in app.text_input)
    app.selectbox(key="toolkit_openai_model").select("gpt-5-mini").run()
    app.selectbox(key="toolkit_claude_model").select("claude-haiku-5-5").run()
    app.radio(key="toolkit_provider").set_value("Claude").run()
    with patch("openai.OpenAI", side_effect=AssertionError("Claude must work without OpenAI")):
        app.text_input(key="toolkit_claude_key").set_value("mock-claude-only").run()
        assert not app.exception and len(app.tabs) >= 5
    app.radio(key="toolkit_provider").set_value("OpenAI").run()
    app.text_input(key="toolkit_openai_key").set_value("mock-openai-only").run()
    assert not app.exception and len(app.tabs) >= 5
    assert app.selectbox(key="toolkit_openai_model").value == "gpt-5-mini"
    assert app.selectbox(key="toolkit_claude_model").value == "claude-haiku-5-5"
    app.button(key="toolkit_clear_keys").click().run()
    assert not app.exception and not any(t.value for t in app.text_input)


def test_claude_routing_and_structured_validation():
    client = toolkit.ClaudeProvider("mock-claude-only")
    model = "claude-sonnet-5-5"
    data = {"cognitive_operations": ["identify"], "reasoning_steps": 1,
            "why_this_level": "recall", "content_concepts": ["numbers"],
            "concept_relationships": "ordering", "surface_features": [], "quality_risks": []}
    with patch("urllib.request.build_opener") as op:
        def reply(result, reason="end_turn"):
            return io.BytesIO(json.dumps({"stop_reason": reason, "content": [
                {"type": "text", "text": json.dumps(result)}]}).encode())
        op.return_value.open.return_value = reply(data)
        result = client.generate_structured(system_prompt="Identify", user_input="Test",
                                            schema=toolkit.EncoderOutput, model=model)
        assert result.reasoning_steps == 1
        req = op.return_value.open.call_args.args[0]
        assert req.full_url == "https://api.anthropic.com/v1/messages"
        assert req.get_header("X-api-key") == "mock-claude-only" and not req.get_header("Authorization")
        assert json.loads(req.data)["model"] == model and b"mock-claude-only" not in req.data
        op.return_value.open.return_value = reply({"stem": "Test", "deconstruct_reasoning": {}})
        assert toolkit._generate_json(client, "Test", model, 1)["stem"] == "Test"
        op.return_value.open.return_value = reply(data, "max_tokens")
        with pytest.raises(ValueError):
            client.generate_json("Test", model)
        with pytest.raises(ValueError):
            client.generate_json("Test", "gpt-5")


def test_claude_uses_local_source_matching():
    client = toolkit.ClaudeProvider("mock-claude-only")
    with patch.object(toolkit.st, "session_state") as state, patch.object(toolkit, "get_embedding") as embed:
        state.source_materials = [{"name": "Synthetic example", "content": "Denominator choice"}]
        toolkit._index_source(client, "Denominator choice", "Synthetic example")
        assert "Denominator" in toolkit._source_context(client, "Choose a denominator")
        assert not embed.called


def test_updated_model_choices_and_request_parameters():
    app = AppTest.from_file(str(Path(toolkit.__file__)), default_timeout=18).run()
    assert not app.exception
    app.selectbox(key="toolkit_openai_model").select("gpt-6.3-astra").run()
    app.selectbox(key="toolkit_claude_model").select("claude-fable-5-2").run()
    assert any("Active model · gpt-6.3-astra" in c.value for c in app.caption)
    app.radio(key="toolkit_provider").set_value("Claude").run()
    assert any("Active model · claude-fable-5-2" in c.value for c in app.caption)
    with patch.object(toolkit.st, "session_state", {"_reasoning_effort": "medium"}):
        kwargs = toolkit._build_api_kwargs("gpt-6.2-sol", [], 1)
        assert kwargs["reasoning_effort"] == "medium" and "temperature" not in kwargs


def test_cross_review_requires_both_keys_and_rejects_misrouting():
    app = AppTest.from_file(str(Path(toolkit.__file__)), default_timeout=18).run()
    app.checkbox(key="toolkit_cross_review").check().run()
    app.text_input(key="toolkit_openai_key").set_value("sk-example").run()
    assert not app.exception and not app.tabs
    assert any("Claude API key" in c.value for c in app.info)
    app.text_input(key="toolkit_claude_key").set_value("sk-wrong-provider").run()
    assert not app.tabs and any("Claude" in c.value for c in app.warning)
    app.checkbox(key="toolkit_cross_review").uncheck().run()
    assert not app.exception and len(app.tabs) == 5


@pytest.mark.parametrize("review_status", ["PASS", "NEEDS_REVISION", "malformed", "unavailable"])
def test_openai_to_claude_workflow(review_status, tmp_path):
    import sqlite3
    from types import SimpleNamespace
    calls = []
    original = "Synthetic case 1. Which quantity? A. Ratio B. Sum. Key: A"
    encoding = dict(cognitive_operations=["compare"], reasoning_steps=1, why_this_level="test",
                    content_concepts=["unique-ratio"], concept_relationships="division",
                    surface_features=[], quality_risks=[])
    rationale = dict(candidate_facing="ratio", sme_facing="compare", audit_facing="fixture")

    def generate(**kwargs):
        schema = kwargs["response_format"]["json_schema"]["name"]
        calls.append((schema, kwargs["model"]))
        assert "mock-" not in json.dumps(kwargs)
        result = {"EncoderOutput": encoding, "RationaleOutput": rationale}[schema]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(result)))])

    def review(request, **kwargs):
        body = json.loads(request.data)
        calls.append(("DecoderOutput", body["model"]))
        assert request.get_header("X-api-key") == "mock-anthropic"
        assert not request.get_header("Authorization")
        assert original in body["messages"][0]["content"] and "unique-ratio" in body["messages"][0]["content"]
        assert "mock-" not in json.dumps(body)
        if review_status == "unavailable":
            raise OSError("Connection refused")
        result = dict(validation_status="PASS" if review_status == "malformed" else review_status,
                      surface_match_score=4 if review_status == "malformed" else 1,
                      cognitive_match_score=0.75, task_match_score=0.5, final_score=0.99,
                      missing_features=[], misleading_features=[])
        return io.BytesIO(json.dumps({"stop_reason": "end_turn", "content": [
            {"type": "text", "text": json.dumps(result)}]}).encode())

    with patch("openai.OpenAI") as api, patch("urllib.request.build_opener") as opener:
        api.return_value.api_key = "mock-openai"
        api.return_value.chat.completions.create.side_effect = generate
        opener.return_value.open.side_effect = review
        app = AppTest.from_file(str(Path(toolkit.__file__)), default_timeout=20).run()
        app.checkbox(key="toolkit_cross_review").check()
        app.text_input(key="toolkit_openai_key").set_value("mock-openai")
        app.text_input(key="toolkit_claude_key").set_value("mock-anthropic")
        app.selectbox(key="toolkit_openai_model").select("gpt-6.3-astra")
        app.selectbox(key="toolkit_claude_model").select("claude-opus-5-5").run()
        assert not app.exception and not calls
        assert api.call_args.kwargs["api_key"] == "mock-openai"
        next(w for w in app.text_area if "Paste Existing Item" in w.label).set_value(original)
        next(w for w in app.button if "Deconstruct & Validate" in w.label).click().run()
        assert not app.exception
        assert calls[:2] == [("EncoderOutput", "gpt-6.3-astra"), ("DecoderOutput", "claude-opus-5-5")]
        if review_status in ("unavailable", "malformed"):
            assert len(calls) == 2 and any("Review incomplete" in w.value for w in app.warning)
            assert not any("PASS" in w.value for w in app.success)
            return
        assert len(calls) == 3 and calls[-1] == ("RationaleOutput", "gpt-6.3-astra")
        assert any(review_status in w.value for w in [*app.warning, *app.success])
        assert any(json.loads(w.value).get("final_score") == 0.7 for w in app.json)
        with sqlite3.connect(tmp_path / "aig_platform.db") as db:
            assert db.execute("SELECT agent_type, model_provider FROM agent_runs WHERE agent_type "
                              "IN ('Encoder','Decoder','Rationale') ORDER BY rowid").fetchall() == [
                ("Encoder", "OpenAI"), ("Decoder", "Anthropic"), ("Rationale", "OpenAI")]


def test_reverse_review_and_component_routing():
    with patch("openai.OpenAI") as api, patch("urllib.request.build_opener") as opener:
        app = AppTest.from_file(str(Path(toolkit.__file__)), default_timeout=20).run()
        app.checkbox(key="toolkit_cross_review").check()
        app.radio(key="toolkit_provider").set_value("Claude")
        app.text_input(key="toolkit_openai_key").set_value("mock-openai")
        app.text_input(key="toolkit_claude_key").set_value("mock-anthropic").run()
        assert any("Review · OpenAI" in w.value for w in app.caption)
        assert not app.checkbox(key="toolkit_review_sources_Claude").value
        app.session_state["toolkit_sources_by_provider"]["Claude"][0].append(
            dict(type="pasted", name="Private", content="Synthetic reference excerpt"))
        app.session_state["item_data"] = dict(stem="Synthetic scenario", question="Synthetic question",
            domain="Numbers", subtopic="Rates", cognitive_level="Analyze", key_features=[],
            options=[], feature_explanations={})
        app.run()
        assert not app.exception
        create = api.return_value.chat.completions.create
        create.return_value.choices[0].message.content = json.dumps(
            dict(validation_status="PASS", source_alignment={}, content_accuracy="test"))
        app.button(key="val_stem").click().run()
        assert not app.exception and not opener.called
        assert create.call_count == 1
        assert "Synthetic reference excerpt" not in str(create.call_args)
        assert app.session_state["validations"]["stem"]["review_provider"] == "OpenAI"
        app.checkbox(key="toolkit_review_sources_Claude").check().run()
        assert not app.session_state["validations"]
        app.button(key="val_stem").click().run()
        assert not app.exception and "Synthetic reference excerpt" in str(create.call_args)
