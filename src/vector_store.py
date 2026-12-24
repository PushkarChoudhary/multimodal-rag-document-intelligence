"""Chunk documents, embed them and store the vectors in ChromaDB."""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    FETCH_K,
    MMR_LAMBDA,
    TOP_K,
)

BATCH_SIZE = 1000


def get_vector_store() -> Chroma:
    """Open the ChromaDB collection, creating it on first use."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL),
        persist_directory=CHROMA_DIR,
    )


def list_sources(store: Chroma) -> list[str]:
    """Return the names of all indexed files."""
    return sorted({item["source"] for item in store.get(include=["metadatas"])["metadatas"]})


def index_documents(store: Chroma, documents: list[Document]) -> int:
    """Index the pages of one file and return the number of chunks stored."""
    source = documents[0].metadata["source"]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)

    # Put the filename in the text so that questions naming a file can match it.
    for chunk in chunks:
        chunk.page_content = f"[Source: {source}]\n{chunk.page_content}"

    # Uploading a file again replaces its earlier version.
    old_ids = store.get(where={"source": source}, include=[])["ids"]
    for start in range(0, len(old_ids), BATCH_SIZE):
        store.delete(ids=old_ids[start : start + BATCH_SIZE])

    for start in range(0, len(chunks), BATCH_SIZE):
        store.add_documents(chunks[start : start + BATCH_SIZE])
    return len(chunks)


def retrieve(store: Chroma, question: str) -> list[Document]:
    """Find chunks that are relevant to the question but not repetitive."""
    return store.max_marginal_relevance_search(
        question, k=TOP_K, fetch_k=FETCH_K, lambda_mult=MMR_LAMBDA
    )
