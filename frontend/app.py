"""
app.py — Streamlit UI for DocMind.

Run with: streamlit run frontend/app.py
(Make sure the FastAPI backend is running on localhost:8000 first.)
"""

import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="DocMind", page_icon="🧠")
st.title("🧠 DocMind — AI Research Agent")

with st.sidebar:
    st.header("Upload a document")
    uploaded = st.file_uploader("PDF or TXT", type=["pdf", "txt"])
    if uploaded and st.button("Ingest"):
        with st.spinner("Indexing..."):
            resp = requests.post(
                f"{API_URL}/upload",
                files={"file": (uploaded.name, uploaded.getvalue())},
            )
        if resp.ok:
            data = resp.json()
            st.success(f"Indexed {data['chunks_indexed']} chunks from {data['filename']}")
        else:
            st.error(f"Upload failed: {resp.text}")

if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    with st.chat_message(role):
        st.write(content)

question = st.chat_input("Ask about your documents...")
if question:
    st.session_state.history.append(("user", question))
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            resp = requests.post(f"{API_URL}/ask", json={"question": question})
        if resp.ok:
            answer = resp.json()["answer"]
        else:
            answer = f"Error: {resp.text}"
        st.write(answer)
        st.session_state.history.append(("assistant", answer))
