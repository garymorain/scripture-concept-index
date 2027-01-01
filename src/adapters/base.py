"""Base abstractions and shared HTML parsing helpers for multi-source ingestion adapters."""

from __future__ import annotations

import copy
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from ref_parser import Citation, extract_citations_from_text, parse_scripture_href


@dataclass(frozen=True)
class SourceConfig:
    """Declarative metadata and copyright/ranking policy for a Gospel Library source."""

    id: str  # e.g. "jtc", "ntsm"
    title: str  # e.g. "Jesus the Christ"
    short_title: str  # e.g. "NT Student Manual"
    abbrev: str  # e.g. "JTC", "NTSM"
    author: str
    year: int
    category: str  # "book" | "manual" | "conference"
    base_url: str
    public_domain: bool
    redistributable_text: bool  # If False, snippets are NEVER exported to public/serving artifacts
    unit_label: str  # e.g. "Chapter", "Talk"
    primary_sections: tuple[str, ...]  # Sections treated as primary body (eligible for clustering)
    sections: dict[str, str]  # section_key -> display label
    secondary_section_penalty: float = -0.02
    default_min_score_static: float = 0.685
    default_min_score_live: float = 0.62

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "short_title": self.short_title,
            "abbrev": self.abbrev,
            "author": self.author,
            "year": self.year,
            "category": self.category,
            "base_url": self.base_url,
            "public_domain": self.public_domain,
            "redistributable_text": self.redistributable_text,
            "unit_label": self.unit_label,
            "primary_sections": list(self.primary_sections),
            "sections": dict(self.sections),
        }


@dataclass
class UnitRecord:
    """One chapter, manual lesson, or conference talk within a source."""

    source_id: str
    unit_id: str  # e.g. "17", "3", "2024-10/57nelson"
    slug: str  # Relative URL path under SourceConfig.base_url (may contain '/')
    title: str
    label: str  # e.g. "Chapter 17"
    order: int
    author: str = ""
    date: str = ""
    scripture_scope: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        out: dict = {
            "slug": self.slug,
            "title": self.title,
            "label": self.label,
            "order": self.order,
        }
        if self.author:
            out["author"] = self.author
        if self.date:
            out["date"] = self.date
        if self.scripture_scope:
            out["scripture_scope"] = self.scripture_scope
        return out


@dataclass
class CitationOccurrence:
    """A scripture citation attached to a specific paragraph."""

    citation: Citation
    origin: str  # "inline" | "heading_scope" | "footnote" | "heading_note" | "unit_scope"


@dataclass
class DocumentParagraph:
    """One parsed paragraph from any indexed source with canonical namespaced ID."""

    source_id: str
    unit_id: str
    slug: str
    unit_title: str
    unit_label: str
    paragraph_id: str  # e.g. "p12"
    section: str  # e.g. "body" | "notes" | "intro" | "commentary" | "study_helps"
    heading: str
    text: str  # Clean full text (local-only; never published for non-redistributable sources)
    snippet: str  # Empty string when redistributable_text is False
    base_url: str
    citations: list[CitationOccurrence] = field(default_factory=list)

    @property
    def pid(self) -> str:
        return f"{self.source_id}:{self.unit_id}:{self.paragraph_id}"

    @property
    def legacy_pid(self) -> str:
        return f"{self.unit_id}:{self.paragraph_id}"

    @property
    def url(self) -> str:
        return f"{self.base_url}/{self.slug}?lang=eng&id={self.paragraph_id}#{self.paragraph_id}"


def clean_html_text(tag: Tag) -> str:
    """Extract clean readable text from an HTML element, omitting footnote markers."""
    cloned = copy.copy(tag)
    soup_frag = BeautifulSoup(str(cloned), "lxml")
    for note_ref in soup_frag.select("a.note-ref, sup.marker"):
        note_ref.decompose()
    raw = soup_frag.get_text(" ", strip=True)
    raw = raw.replace("\xa0", " ")
    raw = re.sub(r"\s+", " ", raw).strip()
    raw = re.sub(r"\s+([,.;:?!\)\]\u201d\u2019])", r"\1", raw)
    raw = re.sub(r"([\(\[\u201c\u2018])\s+", r"\1", raw)
    return raw


def make_snippet(text: str, max_chars: int = 210) -> str:
    """Create a concise, word-boundary-safe preview snippet (for public-domain sources only)."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-—–")
    return f"{cut}…"


def extract_citations_from_element(tag: Tag) -> list[Citation]:
    """Extract supported scripture citations from <a class='scripture-ref'> links + regex fallback."""
    citations: list[Citation] = []
    seen_keys: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()

    # 1. Structured scripture-ref links (authoritative; resolves implicit book names like "17:5, 24")
    for a in tag.select("a.scripture-ref"):
        href = a.get("href") or ""
        anchor_text = " ".join(a.get_text(" ", strip=True).replace("\xa0", " ").split())
        cit = parse_scripture_href(href, anchor_text)
        if cit is not None:
            sig = (cit.book, cit.verses, cit.chapters)
            if sig not in seen_keys:
                seen_keys.add(sig)
                citations.append(cit)

    # 2. Regex fallback for any unlinked citation in text
    plain = clean_html_text(tag)
    existing_keys: set[str] = set()
    for c in citations:
        existing_keys.update(c.keys)

    for cit in extract_citations_from_text(plain, case_sensitive_book=True):
        if any(k not in existing_keys for k in cit.keys):
            sig = (cit.book, cit.verses, cit.chapters)
            if sig not in seen_keys:
                seen_keys.add(sig)
                citations.append(cit)

    return citations


def write_source_corpus_jsonl(paragraphs: list[DocumentParagraph], out_path: Path) -> None:
    """Write local-only paragraph corpus JSONL (gitignored data/raw/) for embedding."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in paragraphs:
            cited_verses: list[str] = []
            cited_chapters: list[str] = []
            for occ in rec.citations:
                cited_verses.extend(occ.citation.verses)
                cited_chapters.extend(occ.citation.chapters)
            row = {
                "pid": rec.pid,
                "legacy_pid": rec.legacy_pid,
                "source_id": rec.source_id,
                "unit_id": rec.unit_id,
                "unit_label": rec.unit_label,
                "slug": rec.slug,
                "unit_title": rec.unit_title,
                "paragraph_id": rec.paragraph_id,
                "section": rec.section,
                "heading": rec.heading,
                "url": rec.url,
                "cited_verses": list(dict.fromkeys(cited_verses)),
                "cited_chapters": list(dict.fromkeys(cited_chapters)),
                "text": rec.text,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class SourceAdapter(ABC):
    """Abstract interface implemented by each Gospel Library source adapter."""

    config: SourceConfig
    default_html_dir: Path
    default_corpus_path: Path

    @abstractmethod
    def fetch(
        self,
        out_dir: Path | None = None,
        *,
        force: bool = False,
        delay: float = 0.35,
        slugs: list[str] | None = None,
    ) -> list[dict]:
        """Download and cache raw HTML pages into gitignored data/raw/<source>_html/."""

    @abstractmethod
    def parse_all(
        self,
        html_dir: Path | None = None,
    ) -> tuple[dict[str, UnitRecord], list[DocumentParagraph]]:
        """Parse cached HTML pages into ordered units and DocumentParagraph records."""

    @abstractmethod
    def format_embedding_document(self, row: dict) -> str:
        """Build synthetic metadata header + local full text for RETRIEVAL_DOCUMENT embedding."""
