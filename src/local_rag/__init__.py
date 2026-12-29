"""LM Studio Local Financial Filing & Actuarial Report RAG Analyst."""

from .engine import (
    DEFAULT_LM_STUDIO_URL,
    BM25Retriever,
    DocumentChunk,
    RAGAnswer,
    RetrievedHit,
    ask_local_rag,
    build_sample_financial_corpus,
    chunk_document,
    load_corpus_directory,
    tokenize,
)
from .report import render_rag_report_html

__all__ = [
    "DEFAULT_LM_STUDIO_URL",
    "DocumentChunk",
    "RetrievedHit",
    "RAGAnswer",
    "BM25Retriever",
    "tokenize",
    "chunk_document",
    "load_corpus_directory",
    "build_sample_financial_corpus",
    "ask_local_rag",
    "render_rag_report_html",
]
