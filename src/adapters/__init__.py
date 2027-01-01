"""Modular source ingestion adapters for Scripture Concept Index (Phase 4)."""

from adapters.base import (
    CitationOccurrence,
    DocumentParagraph,
    SourceAdapter,
    SourceConfig,
    UnitRecord,
    clean_html_text,
    extract_citations_from_element,
    make_snippet,
)
from adapters.registry import SOURCE_REGISTRY, get_adapter, get_adapters, list_source_ids

__all__ = [
    "CitationOccurrence",
    "DocumentParagraph",
    "SOURCE_REGISTRY",
    "SourceAdapter",
    "SourceConfig",
    "UnitRecord",
    "clean_html_text",
    "extract_citations_from_element",
    "get_adapter",
    "get_adapters",
    "list_source_ids",
    "make_snippet",
]
