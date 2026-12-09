# pages/1_Chat.py
import streamlit as st
from components.chat import init_session, render_messages
from components.sidebar import render_sidebar
from utils.clients import get_openai_client

st.set_page_config(page_title="Chat", page_icon="💬")
st.title("💬 AI Chat")

model, temperature = render_sidebar()
client = get_openai_client()

init_session("chat_messages")
if st.sidebar.button("Clear chat"):
    st.session_state.chat_messages = []
    st.rerun()

render_messages(st.session_state.chat_messages)

if prompt := st.chat_input("Tulis pesan..."):
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=st.session_state.chat_messages,
            stream=True,
        )
        reply = st.write_stream(
            chunk.choices[0].delta.content
            for chunk in stream
            if chunk.choices and chunk.choices[0].delta.content
        )
    st.session_state.chat_messages.append({"role": "assistant", "content": reply})
