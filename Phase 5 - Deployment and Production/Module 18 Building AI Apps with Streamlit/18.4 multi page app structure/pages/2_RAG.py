# pages/2_RAG.py
import streamlit as st
from components.chat import init_session, render_messages
from components.sidebar import render_sidebar
from utils.clients import get_openai_client
from utils.rag import index_document, retrieve_context

st.set_page_config(page_title="RAG Chat", page_icon="📚", layout="wide")
st.title("📚 RAG Document Chat")

model, temperature = render_sidebar()
client = get_openai_client()

init_session("rag_messages")
if "rag_files" not in st.session_state:
    st.session_state.rag_files = []
if "rag_doc_counter" not in st.session_state:
    st.session_state.rag_doc_counter = 0

with st.sidebar:
    uploaded = st.file_uploader(
        "Upload .txt / .md",
        type=["txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded:
        for file in uploaded:
            if file.name not in st.session_state.rag_files:
                with st.spinner(f"Indexing {file.name}..."):
                    text = file.read().decode("utf-8", errors="ignore")
                    n = index_document(text, file.name, st.session_state.rag_doc_counter)
                    st.session_state.rag_doc_counter += 1
                    st.session_state.rag_files.append(file.name)
                    st.success(f"{file.name}: {n} chunks")
    k = st.slider("Chunks to retrieve", 1, 8, 4)

render_messages(st.session_state.rag_messages)

if query := st.chat_input("Tanyakan tentang dokumen Anda..."):
    st.session_state.rag_messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    chunks = retrieve_context(query, k=k)
    context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."
    system_prompt = (
        "Answer the user's question using ONLY the context below.\n"
        f"Context:\n{context}"
    )

    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                *st.session_state.rag_messages,
            ],
            stream=True,
        )
        reply = st.write_stream(
            chunk.choices[0].delta.content
            for chunk in stream
            if chunk.choices and chunk.choices[0].delta.content
        )
    st.session_state.rag_messages.append({"role": "assistant", "content": reply})
