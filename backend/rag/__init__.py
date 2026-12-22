"""Aurelia Wealth · 曜金智投 — Hybrid Financial Knowledge Base (BM25 + FAISS/BGE-M3 + RRF)."""

from .hybrid_kb import (
    CURATED_FINANCIAL_CORPUS,
    DEFAULT_CUSTOM_DOCS_PATH,
    KB_CATEGORIES,
    BGEM3PluggableEmbedder,
    HybridFinancialKB,
    KnowledgeDocument,
    add_document,
    get_default_kb,
    get_kb_stats,
    hybrid_search,
)

__all__ = [
    "CURATED_FINANCIAL_CORPUS",
    "DEFAULT_CUSTOM_DOCS_PATH",
    "KB_CATEGORIES",
    "BGEM3PluggableEmbedder",
    "HybridFinancialKB",
    "KnowledgeDocument",
    "get_default_kb",
    "hybrid_search",
    "add_document",
    "get_kb_stats",
]
