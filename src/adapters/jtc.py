"""Jesus the Christ (James E. Talmage, 1915, public domain) source adapter."""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urljoin

import requests

from adapters.base import (
    CitationOccurrence,
    DocumentParagraph,
    SourceAdapter,
    SourceConfig,
    UnitRecord,
)
from fetch_jtc import BASE_URL as SITE_BASE_URL
from fetch_jtc import BOOK_PATH, USER_AGENT, discover_slugs_from_toc, fetch_url
from parse_jtc import BASE_URL as JTC_BASE_URL
from parse_jtc import parse_all_chapters

JTC_CONFIG = SourceConfig(
    id="jtc",
    title="Jesus the Christ",
    short_title="Jesus the Christ",
    abbrev="JTC",
    author="James E. Talmage",
    year=1915,
    category="book",
    base_url=JTC_BASE_URL,
    public_domain=True,
    redistributable_text=True,
    unit_label="Chapter",
    primary_sections=("body",),
    sections={"body": "Body", "notes": "Notes to Chapter"},
    secondary_section_penalty=-0.02,
    default_min_score_static=0.685,
    default_min_score_live=0.62,
)


def _compress_refs(cited_verses: list[str], cited_chapters: list[str], max_groups: int = 12) -> str:
    from embed_corpus import compress_verse_refs

    return compress_verse_refs(cited_verses, cited_chapters, max_groups=max_groups)


class JTCAdapter(SourceAdapter):
    """Adapter wrapping cached Jesus the Christ HTML parsing (42 chapters, public domain)."""

    config = JTC_CONFIG
    default_html_dir = Path("data/raw/jtc_html")
    default_corpus_path = Path("data/raw/jtc_paragraphs.jsonl")

    def fetch(
        self,
        out_dir: Path | None = None,
        *,
        force: bool = False,
        delay: float = 0.4,
        slugs: list[str] | None = None,
    ) -> list[dict]:
        dest_dir = out_dir or self.default_html_dir
        dest_dir.mkdir(parents=True, exist_ok=True)

        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})

        toc_path = dest_dir / "toc.html"
        if force or not toc_path.exists():
            toc_url = f"{SITE_BASE_URL}{BOOK_PATH}?lang=eng"
            toc_html = fetch_url(session, toc_url)
            toc_path.write_text(toc_html, encoding="utf-8")
            time.sleep(delay)
        else:
            toc_html = toc_path.read_text(encoding="utf-8")

        discovered = discover_slugs_from_toc(toc_html)
        (dest_dir / "manifest.json").write_text(
            json.dumps(discovered, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        requested = (
            [s for s in slugs if s != "toc"]
            if slugs
            else ([e["slug"] for e in discovered] or [f"chapter-{i}" for i in range(1, 43)])
        )

        for slug in requested:
            dest = dest_dir / f"{slug}.html"
            if dest.exists() and not force:
                continue
            url = urljoin(SITE_BASE_URL, f"{BOOK_PATH}/{slug}?lang=eng")
            dest.write_text(fetch_url(session, url), encoding="utf-8")
            time.sleep(delay)

        return discovered

    def parse_all(
        self,
        html_dir: Path | None = None,
    ) -> tuple[dict[str, UnitRecord], list[DocumentParagraph]]:
        src_dir = html_dir or self.default_html_dir
        chapters_meta, jtc_paragraphs = parse_all_chapters(src_dir)

        units: dict[str, UnitRecord] = {}
        for ch_num, ch_info in sorted(chapters_meta.items()):
            uid = str(ch_num)
            units[uid] = UnitRecord(
                source_id=self.config.id,
                unit_id=uid,
                slug=ch_info["slug"],
                title=ch_info["title"],
                label=f"Chapter {ch_num}",
                order=ch_num,
                author=self.config.author,
            )

        docs: list[DocumentParagraph] = []
        for p in jtc_paragraphs:
            uid = str(p.chapter)
            docs.append(
                DocumentParagraph(
                    source_id=self.config.id,
                    unit_id=uid,
                    slug=p.slug,
                    unit_title=p.chapter_title,
                    unit_label=f"Chapter {p.chapter}",
                    paragraph_id=p.paragraph_id,
                    section=p.section,
                    heading=p.heading,
                    text=p.text,
                    snippet=p.snippet if self.config.redistributable_text else "",
                    base_url=self.config.base_url,
                    citations=[
                        CitationOccurrence(citation=occ.citation, origin=occ.origin)
                        for occ in p.citations
                    ],
                )
            )

        return units, docs

    def format_embedding_document(self, row: dict) -> str:
        """Exact Phase 2 JTC embedding document format (preserves 100% cache compatibility)."""
        unit_id = row.get("unit_id") or row.get("chapter")
        unit_title = row.get("unit_title") or row.get("chapter_title")
        header_parts = [f"Chapter {unit_id}: {unit_title}"]
        heading = (row.get("heading") or "").strip()
        if heading:
            header_parts.append(f"Topic: {heading}")
        elif row.get("section") == "notes":
            header_parts.append(f"Topic: Notes to Chapter {unit_id}")

        refs = _compress_refs(
            row.get("cited_verses") or [],
            row.get("cited_chapters") or [],
        )
        if refs:
            header_parts.append(f"Verses: {refs}")

        header = " | ".join(header_parts)
        return f"{header}\n{row['text']}"
