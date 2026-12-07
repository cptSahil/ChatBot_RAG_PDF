import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/api")

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📚")
st.title("📚 PDF Question Answering Chatbot")
st.caption("Upload PDFs, then ask questions grounded in their content.")

with st.sidebar:
    st.header("Upload a PDF")
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"])
    if st.button("Upload and index", disabled=uploaded is None):
        with st.spinner("Extracting, chunking and indexing PDF..."):
            try:
                response = requests.post(
                    f"{API_URL}/upload",
                    files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                    timeout=300,
                )
                if response.ok:
                    st.success(response.json())
                else:
                    st.error(response.text)
            except requests.RequestException as exc:
                st.error(f"Could not reach API: {exc}")

    st.divider()
    st.subheader("Indexed documents")
    try:
        docs = requests.get(f"{API_URL}/documents", timeout=10).json()
        for doc in docs["documents"]:
            st.write(f"📄 {doc['filename']} — {doc['chunks']} chunks")
        st.caption(f"Total chunks: {docs['total_chunks']}")
    except requests.RequestException:
        st.info("Start the FastAPI server to see indexed documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.write(f"**{source['filename']} — page {source['page']}**")
                    st.caption(source["excerpt"])

question = st.chat_input("Ask something about your uploaded PDFs...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your PDFs and generating an answer..."):
            try:
                response = requests.post(
                    f"{API_URL}/chat", json={"question": question}, timeout=120
                )
                response.raise_for_status()
                result = response.json()
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Sources"):
                        for source in result["sources"]:
                            st.write(f"**{source['filename']} — page {source['page']}**")
                            st.caption(source["excerpt"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                })
            except requests.RequestException as exc:
                error = f"Request failed: {exc}"
                st.error(error)
                st.session_state.messages.append({"role": "assistant", "content": error})
