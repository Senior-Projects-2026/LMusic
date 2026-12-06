"""Retrieval-augmented generation (RAG) pipeline for LMusic.

Modules:
    config      settings read from environment variables
    schema      stanza payload and retrieval result types
    sparse      Romanian BM25 sparse encoder
    embeddings  dense embedders (LM Studio and an offline fake)
    llm         chat clients (LM Studio and an offline fake)
    store       Qdrant collection: indexing and hybrid search
"""
