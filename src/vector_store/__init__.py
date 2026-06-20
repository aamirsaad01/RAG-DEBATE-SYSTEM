"""Vector store: Chroma persistence, embeddings, ingestion, and retrieval."""

from src.vector_store.chroma_manager import (
    COLLECTION_NAME,
    delete_collection,
    get_chroma_path,
    get_client,
    get_or_create_collection,
)
from src.vector_store.embeddings import (
    clear_embedder_cache,
    embed_query,
    embed_texts,
    get_sentence_transformer,
)
from src.vector_store.ingestion import (
    ingest_directory,
    ingest_files,
    load_raw_text,
)
from src.vector_store.query_engine import query_vector_db

__all__ = [
    "COLLECTION_NAME",
    "clear_embedder_cache",
    "delete_collection",
    "embed_query",
    "embed_texts",
    "get_chroma_path",
    "get_client",
    "get_or_create_collection",
    "get_sentence_transformer",
    "ingest_directory",
    "ingest_files",
    "load_raw_text",
    "query_vector_db",
]
