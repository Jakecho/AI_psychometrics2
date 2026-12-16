"""Session-only credentials for the two fixed specialist API destinations."""
import os
import streamlit as st

PROVIDERS = {
    "openai": ("OpenAI (ChatGPT)", "ITEMDEV_OPENAI_MODEL"),
    "anthropic": ("Anthropic (Claude)", "ITEMDEV_ANTHROPIC_MODEL"),
}


def _reset_approvals():
    for name in list(st.session_state):
        if isinstance(name, str) and "::specialist:" in name and ":approve:" in name:
            st.session_state[name] = False


def clear_session_keys():
    for provider in PROVIDERS:
        st.session_state[f"itemdev_{provider}_key"] = ""
        st.session_state.pop(f"itemdev_{provider}_model", None)
    _reset_approvals()


def session_settings():
    """Read only this session's specialist settings. Never cache or export."""
    return {
        provider: (key, st.session_state.get(f"itemdev_{provider}_model", "").strip())
        for provider in PROVIDERS
        if (key := st.session_state.get(f"itemdev_{provider}_key", "").strip())
    }


def render_specialist_keys():
    with st.expander("Specialist API keys", expanded=True):
        st.caption("Use only on a trusted host. Keys go to this app server for this session. "
                   "Blank fields use server settings if available.")
        for provider, (label, model_env) in PROVIDERS.items():
            value = st.text_input(
                f"{label} API key", type="password", key=f"itemdev_{provider}_key",
                autocomplete="off", on_change=_reset_approvals,
            )
            if value.strip() and not os.getenv(model_env, "").strip():
                st.text_input(f"{label} model ID", key=f"itemdev_{provider}_model",
                              help="Your approved model ID if the specialist has no preset model.",
                              on_change=_reset_approvals)
        st.button("Clear session keys", key="itemdev_clear_keys", on_click=clear_session_keys)
        st.caption("For Family Medicine specialists only. Enable AI assistance and approve a request to use them.")
