"""
18.1 Why Streamlit for AI Apps
Streamlit turns Python scripts into interactive web applications with no HTML,
CSS, or JavaScript. For AI applications it offers:
- Chat primitives: st.chat_message and st.chat_input
- Session state: persists conversation history across reruns
- Streaming: st.write_stream displays LLM tokens as they arrive
- File upload: built-in widget for PDFs, images, CSVs
- Caching: @st.cache_resource caches expensive objects across sessions

Run any Streamlit app: streamlit run app.py
Open http://localhost:8501 in your browser.
"""

if __name__ == "__main__":
    print("Run Streamlit apps using: streamlit run <filename>.py")
