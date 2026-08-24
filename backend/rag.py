"""
rag.py — Retrieval-Augmented Generation pipeline.

Handles: loading a doc -> chunking -> embedding -> storing in Chroma,
and retrieving relevant chunks for a query.

This is the piece that maps directly to the JD's "RAG" and
"vector databases (Chroma DB)" requirements.
"""

import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

CHROMA_DIR = os.getenv("CHROMA_DIR", "./data/chroma_store")

_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120,
)


def _load_file(path: str):
    if path.lower().endswith(".pdf"):
        return PyPDFLoader(path).load()
    return TextLoader(path, encoding="utf-8").load()


def ingest_document(path: str, filename: str) -> int:
    """Load a file, split it, embed it, and add it to the vector store.
    Returns the number of chunks stored."""
    docs = _load_file(path)
    for d in docs:
        d.metadata["source"] = filename

    chunks = _splitter.split_documents(docs)

    store = Chroma(
        collection_name="docmind",
        embedding_function=_embeddings,
        persist_directory=CHROMA_DIR,
    )
    store.add_documents(chunks)
    return len(chunks)


def retrieve(query: str, k: int = 4):
    """Return the top-k most relevant chunks for a query, with sources."""
    store = Chroma(
        collection_name="docmind",
        embedding_function=_embeddings,
        persist_directory=CHROMA_DIR,
    )
    results = store.similarity_search(query, k=k)
    return [
        {"content": r.page_content, "source": r.metadata.get("source", "unknown")}
        for r in results
    ]
