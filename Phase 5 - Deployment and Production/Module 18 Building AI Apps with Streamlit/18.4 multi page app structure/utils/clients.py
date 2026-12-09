# utils/clients.py
import os
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

def _get_secret(key: str, default: str | None = None) -> str | None:
    if val := os.environ.get(key):
        return val
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return default

@st.cache_resource
def get_openai_client() -> OpenAI:
    if sumopod_key := _get_secret("SUMOPOD_API_KEY"):
        base_url = _get_secret("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
        return OpenAI(api_key=sumopod_key, base_url=base_url)
    if openrouter_key := _get_secret("OPENROUTER_API_KEY"):
        return OpenAI(api_key=openrouter_key, base_url="https://openrouter.ai/api/v1")
    return OpenAI(api_key=_get_secret("OPENAI_API_KEY"))

def get_default_llm_model() -> str:
    return _get_secret("SUMOPOD_LLM_MODEL", "deepseek-v4-flash") or "deepseek-v4-flash"

def get_default_embed_model() -> str:
    return _get_secret("SUMOPOD_EMBED_MODEL", "text-embedding-3-large") or "text-embedding-3-large"
