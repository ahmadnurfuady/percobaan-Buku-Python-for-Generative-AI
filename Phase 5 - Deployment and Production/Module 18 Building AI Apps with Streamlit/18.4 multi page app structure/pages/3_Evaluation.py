# pages/3_Evaluation.py
import json
import streamlit as st
from components.sidebar import render_sidebar
from utils.clients import get_openai_client

st.set_page_config(page_title="Evaluation", page_icon="📊")
st.title("📊 LLM-as-Judge Evaluation")

model, _ = render_sidebar()
client = get_openai_client()

question = st.text_input("Question", value="Apa itu RAG?")
context = st.text_area(
    "Retrieved Context",
    value="RAG (Retrieval-Augmented Generation) menggabungkan pencarian dokumen eksternal dengan LLM.",
)
answer = st.text_area(
    "Model Answer",
    value="RAG adalah teknik yang menggabungkan retrieval dokumen eksternal dan generasi teks oleh LLM.",
)

if st.button("Evaluate Faithfulness"):
    with st.spinner("Menilai jawaban..."):
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": 'Score faithfulness (0.0-1.0) of the answer based on context. Return JSON: {"score": float, "reason": "..."}',
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\nContext: {context}\nAnswer: {answer}",
                },
            ],
        )
        result = json.loads(resp.choices[0].message.content)
        st.metric("Faithfulness Score", f"{result.get('score', 0.0):.2f}")
        st.write("**Reason:**", result.get("reason", ""))
