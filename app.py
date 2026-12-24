"""Streamlit interface for the Multimodal RAG Assistant."""

import streamlit as st

from src.document_loader import SUPPORTED_TYPES, load_document
from src.rag_chain import PROVIDERS, answer_question
from src.vector_store import get_vector_store, index_documents, list_sources, retrieve

TITLE = "Multimodal RAG Assistant for Document Intelligence"

st.set_page_config(page_title=TITLE, page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model...")
def load_store():
    return get_vector_store()


def show_sources(sources: list[str]) -> None:
    if sources:
        with st.expander("Retrieved sources"):
            for source in sources:
                st.text(source)


store = load_store()
messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader(
        "Upload PDF, Word or image files",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
    )
    if st.button("Process documents", type="primary", disabled=not files):
        for file in files:
            with st.spinner(f"Processing {file.name}..."):
                try:
                    count = index_documents(store, load_document(file.name, file.getvalue()))
                    st.success(f"{file.name}: {count} chunks indexed")
                except Exception as error:
                    st.error(f"{file.name}: {error}")

    indexed = list_sources(store)
    if indexed:
        st.subheader("Indexed files")
        for name in indexed:
            st.text(name)

    st.divider()
    provider = st.selectbox("Answer model", PROVIDERS)
    if st.button("Clear chat"):
        messages.clear()
    if st.button("Delete all documents"):
        store.reset_collection()
        messages.clear()
        st.rerun()

st.title(TITLE)
st.caption("Ask questions about your documents and get answers with sources.")

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources", []))

if question := st.chat_input("Ask a question about your documents", disabled=not indexed):
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                chunks = retrieve(store, question)
                answer = answer_question(question, chunks, provider)
            sources = sorted(
                {f"{c.metadata['source']}, page {c.metadata['page']}" for c in chunks}
            )
            st.markdown(answer)
            show_sources(sources)
            messages.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as error:
            st.error(f"Could not answer the question: {error}")
