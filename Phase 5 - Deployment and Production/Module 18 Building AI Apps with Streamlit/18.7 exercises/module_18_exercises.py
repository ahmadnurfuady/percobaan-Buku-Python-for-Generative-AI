EXERCISES = """
# 18.7 Module 18 Exercises

1. **Model Comparison App**: Pengguna mengetik prompt, aplikasi memanggil dua model secara bersamaan (menggunakan `asyncio.gather`), lalu menampilkan respons berdampingan beserta latency dan jumlah token.
2. **Conversation Export**: Tambahkan tombol di sidebar pada basic chat app untuk menserialisasi `st.session_state.messages` ke JSON dan menyediakannya lewat `st.download_button`.
3. **Image Q&A App**: Pengguna mengunggah gambar PNG/JPG, aplikasi mengirimnya ke model multimodal dengan pertanyaan teks (menggunakan base64 encoding), lalu melakukan streaming respons.
4. **Usage Analytics di RAG Chat App**: Catat total query, total token yang digunakan, dan rata-rata latency retrieval per sesi, lalu tampilkan dashboard metrik live di sidebar menggunakan `st.metric`.
""".strip()

if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        in_streamlit = get_script_run_ctx() is not None
    except Exception:
        in_streamlit = False

    if in_streamlit:
        import streamlit as st
        st.set_page_config(page_title="Module 18 Exercises", page_icon="📝")
        st.markdown(EXERCISES)
        st.info("File ini berisi daftar latihan Modul 18 untuk diimplementasikan.")
    else:
        print(EXERCISES)
