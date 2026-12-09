# Correct use of @st.cache_resource and @st.cache_data
import streamlit as st
import chromadb
from openai import OpenAI

# @st.cache_resource: for objects that are NOT serialisable
# (API clients, DB connections, loaded models)
# Created once per server process, shared across all sessions
@st.cache_resource
def get_vector_store(persist_dir: str = "/tmp/chroma"):
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})

# @st.cache_data: for serialisable data (DataFrames, dicts, lists)
# Cached per unique set of arguments, per session
@st.cache_data(ttl=3600)  # expire after 1 hour
def load_benchmark_results(filepath: str) -> list[dict]:
    import json
    with open(filepath) as f:
        return json.load(f)

# Progress indicators for long operations
def index_with_progress(texts: list[str], filenames: list[str]) -> None:
    import time
    progress = st.progress(0, text="Indexing documents...")
    status = st.empty()
    for i, (text, name) in enumerate(zip(texts, filenames)):
        status.caption(f"Processing {name}...")
        time.sleep(0.5)  # simulasi proses indexing
        progress.progress((i + 1) / len(texts), text=f"Indexed {i + 1}/{len(texts)}")
    progress.empty()
    status.empty()
    st.success(f"Indexed {len(texts)} documents.")

# ── Interactive Demo UI ───────────────────────────────────────────────────────
if __name__ == "__main__":
    st.set_page_config(page_title="Streamlit Performance Patterns", page_icon="⚡")
    st.title("⚡ Streamlit Performance Patterns")

    st.subheader("1. `@st.cache_resource` (Vector Store)")
    collection = get_vector_store()
    st.info(f"ChromaDB collection `{collection.name}` siap (jumlah dokumen: {collection.count()}).")

    st.subheader("2. Progress Indicator (`st.progress` & `st.empty`)")
    sample_files = ["bab_1.md", "bab_2.md", "bab_3.md", "bab_4.md"]
    sample_texts = [f"Sample content for {f}" for f in sample_files]
    if st.button("Simulasikan Indexing Dokumen"):
        index_with_progress(sample_texts, sample_files)
