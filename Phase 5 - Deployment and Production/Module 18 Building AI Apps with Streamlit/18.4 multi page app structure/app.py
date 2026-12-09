# app.py - Entry point (Home page)
import streamlit as st
from components.sidebar import render_sidebar

st.set_page_config(
    page_title="Multi-Page AI App",
    page_icon="🤖",
    layout="wide",
)

model, temperature = render_sidebar()

st.title("🤖 Multi-Page AI Workspace")
st.markdown(
    """
Selamat datang di aplikasi **Multi-Page Streamlit** sesuai struktur Modul 18.4.

Pilih halaman di sidebar sebelah kiri:
- **1 Chat**: Percakapan langsung dengan LLM.
- **2 RAG**: Upload dokumen `.txt` / `.md` dan ajukan pertanyaan berbasis konteks.
- **3 Evaluation**: Uji kualitas jawaban menggunakan pola *LLM-as-Judge*.
"""
)

st.info(f"Model aktif: `{model}` · Temperature: `{temperature}`")
