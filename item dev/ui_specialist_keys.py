"""Session-only credentials for the two fixed specialist API destinations."""
import json
import os
from pathlib import Path
import streamlit as st

PROVIDERS = {
    "openai": ("OpenAI (ChatGPT)", "ITEMDEV_OPENAI_MODEL"),
    "anthropic": ("Anthropic (Claude)", "ITEMDEV_ANTHROPIC_MODEL"),
}


MODEL_CATALOG = Path(__file__).with_name("model_options.json")
PRESET = "Use configured model"
CUSTOM = "Custom model ID"


def _reset_approvals():
    for name in list(st.session_state):
        if isinstance(name, str) and "::specialist:" in name and ":approve:" in name:
            st.session_state[name] = False


def clear_session_keys():
    for provider in PROVIDERS:
        st.session_state[f"itemdev_{provider}_key"] = ""
        st.session_state.pop(f"itemdev_{provider}_model", None)
        st.session_state.pop(f"itemdev_{provider}_choice", None)
    _reset_approvals()


def session_settings():
    """Read only this session's specialist settings. Never cache or export."""
    settings = {}
    for provider in PROVIDERS:
        key = st.session_state.get(f"itemdev_{provider}_key", "").strip()
        if key:
            choice = st.session_state.get(f"itemdev_{provider}_choice", PRESET)
            if choice == CUSTOM:
                choice = st.session_state.get(f"itemdev_{provider}_model", "").strip()
            settings[provider] = (key, "" if choice == PRESET else choice)
    return settings


def render_specialist_keys():
    # Pick up new model IDs on rerun even when the hosted process retains imports.
    models = json.loads(MODEL_CATALOG.read_text(encoding="utf-8"))
    with st.expander("Specialist API keys and models", expanded=True):
        st.caption("Use only on a trusted host. Keys go to this app server for this session. "
                   "Blank fields use server settings if available.")
        for provider, (label, model_env) in PROVIDERS.items():
            st.text_input(
                f"{label} API key", type="password", key=f"itemdev_{provider}_key",
                autocomplete="off", on_change=_reset_approvals,
            )
            options = models[provider]
            if os.getenv(model_env, "").strip():
                options = [PRESET, *options]
            name = "OpenAI" if provider == "openai" else "Claude"
            choice = st.selectbox(f"{name} model", [*options, CUSTOM],
                                  key=f"itemdev_{provider}_choice", on_change=_reset_approvals)
            if choice == CUSTOM:
                st.text_input(f"{label} model ID", key=f"itemdev_{provider}_model",
                              on_change=_reset_approvals)
        st.caption("Model choices apply with your own key. Server keys use server models. "
                   "Role-specific models take priority. Check the model before approving each request.")
        st.button("Clear session keys", key="itemdev_clear_keys", on_click=clear_session_keys)
        st.caption("For Family Medicine specialists only. Enable AI assistance and approve a request to use them.")
