# components/sidebar.py
import streamlit as st
from utils.clients import get_default_llm_model

def render_sidebar() -> tuple[str, float]:
    """Shared sidebar settings across pages."""
    with st.sidebar:
        st.header("Settings")
        default_model = get_default_llm_model()
        model = st.selectbox(
            "Model",
            [default_model, "gpt-4o-mini", "gpt-4o"],
        )
        temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
        st.divider()
        st.caption("Powered by Sumopod Router")
    return model, temperature
