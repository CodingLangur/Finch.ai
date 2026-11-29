"""Retrieval subsystem for Finch.ai: vector embeddings, cosine ranking (sqlite-vec), and Reciprocal Rank Fusion."""
from .embeddings import BaseEmbedder, MockEmbedder, OllamaEmbedder, get_embedder
from .indexer import DocumentIndexer, chunk_text
from .search import (
    DocumentSearchResult,
    SearchResult,
    TranscriptTurn,
    SessionTranscript,
    HybridSearchResult,
    search_keyword,
    load_session_transcript,
    search_hybrid,
    search_hybrid_sync,
    search_documents_hybrid,
)

__all__ = [
    "BaseEmbedder",
    "MockEmbedder",
    "OllamaEmbedder",
    "get_embedder",
    "DocumentIndexer",
    "chunk_text",
    "DocumentSearchResult",
    "SearchResult",
    "TranscriptTurn",
    "SessionTranscript",
    "HybridSearchResult",
    "search_keyword",
    "load_session_transcript",
    "search_hybrid",
    "search_hybrid_sync",
    "search_documents_hybrid",
]
