GUIDE = """
# 18.6 Deploying to Streamlit Cloud

1. Push your app to a public GitHub repo
2. Create `requirements.txt`:
   ```bash
   pip freeze > requirements.txt
   ```
   Atau tentukan versi secara manual:
   - `streamlit==1.56.0`
   - `openai==2.32.0`
   - `chromadb==1.1.1`
   - `python-dotenv==1.0.0`
3. Tambahkan `.streamlit/secrets.toml` ke `.gitignore`:
   ```bash
   echo ".streamlit/secrets.toml" >> .gitignore
   ```
4. Buka **share.streamlit.io**:
   - **New app** → pilih repo / branch / file (mis. `app.py`)
   - **Advanced settings** → tambahkan secrets (`SUMOPOD_API_KEY`, `SUMOPOD_BASE_URL`, `SUMOPOD_LLM_MODEL`, `SUMOPOD_EMBED_MODEL`)
   - **Deploy**
""".strip()

if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        in_streamlit = get_script_run_ctx() is not None
    except Exception:
        in_streamlit = False

    if in_streamlit:
        import streamlit as st
        st.set_page_config(page_title="Deploy to Streamlit Cloud", page_icon="☁️")
        st.markdown(GUIDE)
    else:
        print(GUIDE)
