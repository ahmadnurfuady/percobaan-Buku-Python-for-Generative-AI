# 18.7 Module 18 Exercises
import asyncio
import base64
import json
import os
import time

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI

load_dotenv()

if os.environ.get("SUMOPOD_API_KEY"):
    API_KEY = os.environ["SUMOPOD_API_KEY"]
    BASE_URL = os.environ.get("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
    DEFAULT_MODEL = os.environ.get("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
elif os.environ.get("OPENROUTER_API_KEY"):
    API_KEY = os.environ["OPENROUTER_API_KEY"]
    BASE_URL = "https://openrouter.ai/api/v1"
    DEFAULT_MODEL = "openai/gpt-4o-mini"
else:
    API_KEY = os.environ.get("OPENAI_API_KEY")
    BASE_URL = None
    DEFAULT_MODEL = "gpt-4o-mini"


def get_sync_client() -> OpenAI:
    return OpenAI(api_key=API_KEY, base_url=BASE_URL)


async def compare_two_models(prompt: str, model_a: str, model_b: str) -> tuple[dict, dict]:
    """Exercise 1: Call two models concurrently with asyncio.gather."""
    aclient = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

    async def _call(model: str) -> dict:
        t0 = time.perf_counter()
        resp = await aclient.chat.completions.create(
            model=model,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        latency = round((time.perf_counter() - t0) * 1000, 1)
        tokens = resp.usage.total_tokens if resp.usage else 0
        return {
            "model": model,
            "text": resp.choices[0].message.content or "",
            "latency_ms": latency,
            "tokens": tokens,
        }

    try:
        return await asyncio.gather(_call(model_a), _call(model_b))
    finally:
        await aclient.close()


def run_streamlit_app():
    import streamlit as st

    st.set_page_config(page_title="Module 18 Exercises", page_icon="🧪", layout="wide")
    st.title("🧪 Module 18 Exercises")

    if "ex_messages" not in st.session_state:
        st.session_state.ex_messages = []
    if "analytics" not in st.session_state:
        st.session_state.analytics = {"queries": 0, "tokens": 0, "latencies": []}

    with st.sidebar:
        st.header("Usage Analytics (Ex 4)")
        a = st.session_state.analytics
        avg_lat = round(sum(a["latencies"]) / len(a["latencies"]), 1) if a["latencies"] else 0.0
        st.metric("Total Queries", a["queries"])
        st.metric("Total Tokens", a["tokens"])
        st.metric("Avg Latency (ms)", avg_lat)
        st.divider()
        st.header("Export Conversation (Ex 2)")
        st.download_button(
            "⬇️ Download Chat JSON",
            data=json.dumps(st.session_state.ex_messages, indent=2),
            file_name="conversation.json",
            mime="application/json",
        )

    tab1, tab2, tab3 = st.tabs(["1. Model Comparison", "2. Chat + Export", "3. Image Q&A"])

    with tab1:
        prompt = st.text_input("Prompt untuk dibandingkan:", value="Jelaskan RAG dalam 2 kalimat.")
        c1, c2 = st.columns(2)
        m1 = c1.text_input("Model A", value=DEFAULT_MODEL)
        m2 = c2.text_input("Model B", value="gpt-4o-mini")
        if st.button("Compare Models"):
            with st.spinner("Memanggil kedua model bersamaan..."):
                res_a, res_b = asyncio.run(compare_two_models(prompt, m1, m2))
            col_a, col_b = st.columns(2)
            for col, res in ((col_a, res_a), (col_b, res_b)):
                col.subheader(res["model"])
                col.caption(f"Latency: {res['latency_ms']} ms · Tokens: {res['tokens']}")
                col.write(res["text"])

    with tab2:
        client = get_sync_client()
        for msg in st.session_state.ex_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        if user_msg := st.chat_input("Tulis pesan..."):
            st.session_state.ex_messages.append({"role": "user", "content": user_msg})
            with st.chat_message("user"):
                st.markdown(user_msg)
            t0 = time.perf_counter()
            resp = client.chat.completions.create(model=DEFAULT_MODEL, messages=st.session_state.ex_messages)
            reply = resp.choices[0].message.content or ""
            lat = round((time.perf_counter() - t0) * 1000, 1)
            tok = resp.usage.total_tokens if resp.usage else 0
            st.session_state.analytics["queries"] += 1
            st.session_state.analytics["tokens"] += tok
            st.session_state.analytics["latencies"].append(lat)
            st.session_state.ex_messages.append({"role": "assistant", "content": reply})
            with st.chat_message("assistant"):
                st.markdown(reply)

    with tab3:
        img_file = st.file_uploader("Upload PNG/JPG", type=["png", "jpg", "jpeg"])
        img_q = st.text_input("Pertanyaan tentang gambar:", value="Jelaskan isi gambar ini.")
        if img_file and st.button("Tanya Gambar"):
            b64 = base64.b64encode(img_file.read()).decode("utf-8")
            mime = img_file.type or "image/png"
            client = get_sync_client()
            stream = client.chat.completions.create(
                model=DEFAULT_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": img_q},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }],
                stream=True,
            )
            st.write_stream(
                ch.choices[0].delta.content for ch in stream if ch.choices and ch.choices[0].delta.content
            )


if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        in_streamlit = get_script_run_ctx() is not None
    except Exception:
        in_streamlit = False

    if in_streamlit:
        run_streamlit_app()
    else:
        print("Module 18 Exercises ready. Run with: streamlit run module_18_exercises.py")
        a, b = asyncio.run(compare_two_models("Say hello in 5 words.", DEFAULT_MODEL, DEFAULT_MODEL))
        print("Concurrent comparison test:", a["latency_ms"], "ms |", b["latency_ms"], "ms")
