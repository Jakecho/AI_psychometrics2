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
