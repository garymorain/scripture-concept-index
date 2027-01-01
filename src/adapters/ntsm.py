"""New Testament Student Manual (Religion 211–212, 2018) source adapter.

Copyright guardrail:
- Raw HTML (data/raw/ntsm_html/) and full paragraph JSONL (data/raw/ntsm_paragraphs.jsonl)
  are strictly local and gitignored (used only to extract citations, headings, and embeddings).
- redistributable_text is False: snippet is ALWAYS empty ("") in exported indexes and serving metadata.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from bs4 import BeautifulSoup, Tag

from adapters.base import (
    CitationOccurrence,
    DocumentParagraph,
    SourceAdapter,
    SourceConfig,
    UnitRecord,
    clean_html_text,
    extract_citations_from_element,
)
from ref_parser import Citation, extract_citations_from_text

SITE_BASE_URL = "https://www.churchofjesuschrist.org"
MANUAL_PATH = "/study/manual/new-testament-student-manual"
NTSM_BASE_URL = f"{SITE_BASE_URL}{MANUAL_PATH}"
USER_AGENT = "ScriptureConceptIndex/0.4 (personal study tool; polite rate-limited fetch)"

NTSM_CONFIG = SourceConfig(
    id="ntsm",
    title="New Testament Student Manual",
    short_title="NT Student Manual",
    abbrev="NTSM",
    author="Seminaries and Institutes of Religion",
    year=2018,
    category="manual",
    base_url=NTSM_BASE_URL,
    public_domain=False,
    redistributable_text=False,
    unit_label="Chapter",
    primary_sections=("commentary", "intro"),
    sections={
        "intro": "Introduction",
        "commentary": "Commentary",
        "study_helps": "Study Helps",
    },
    secondary_section_penalty=-0.02,
    default_min_score_static=0.685,
    default_min_score_live=0.62,
)

_CHAPTER_TITLE_RE = re.compile(r"^Chapter\s+(\d+)\s*[:.\-—–]?\s*(.*)$", re.IGNORECASE)
_STUDY_HELPS_RE = re.compile(
    r"^(?:Points\s+to\s+Ponder|Suggested\s+Assignments|Study\s+Helps|Review|Discussion\s+Questions)\b",
    re.IGNORECASE,
)


def discover_ntsm_toc(toc_html: str) -> list[dict]:
    """Extract ordered chapter entries (supporting multi-segment slugs) from NTSM TOC HTML.

    Skips non-chapter front matter ('title-page', 'introduction') and keeps all numbered
    chapters (Chapters 1..56) with their exact relative URL slugs.
    """
    soup = BeautifulSoup(toc_html, "lxml")
    prefix = f"{MANUAL_PATH}/"
    seen: set[str] = set()
    entries: list[dict] = []

    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not href.startswith(prefix):
            continue
        path_only = href.split("?", 1)[0].split("#", 1)[0].rstrip("/")
        slug = path_only[len(prefix) :]
        if not slug or slug in seen:
            continue
        seen.add(slug)

        raw_title = " ".join(a.get_text(" ", strip=True).replace("\xa0", " ").split())
        m = _CHAPTER_TITLE_RE.match(raw_title)
        if not m:
            continue
        ch_num = int(m.group(1))
        clean_title = m.group(2).strip() or raw_title
        entries.append(
            {
                "unit_id": str(ch_num),
                "order": ch_num,
                "label": f"Chapter {ch_num}",
                "slug": slug,
                "title": clean_title,
                "toc_title": raw_title,
                "path": path_only,
            }
        )

    entries.sort(key=lambda e: e["order"])
    return entries


def _is_inside_figure_or_aside(tag: Tag) -> bool:
    """Return True if tag is inside a <figure>/<aside> or has a figure*/aside* ID."""
    eid = tag.get("id") or ""
    if eid.startswith(("figure", "aside")):
        return True
    for parent in tag.parents:
        if parent.name in ("figure", "aside"):
            return True
    return False


def _extract_scripture_scope(title: str) -> list[str]:
    """Extract canonical chapter keys from an NTSM chapter title like 'Matthew 5–7'."""
    cits = extract_citations_from_text(title, case_sensitive_book=False, allow_chapter_only=True)
    # Also handle bare single-chapter book names in titles like "Chapter 47: 1 Timothy, 2 Timothy, Titus, and Philemon"
    scope: list[str] = []
    for cit in cits:
        for ch_key in cit.chapters:
            if ch_key not in scope:
                scope.append(ch_key)
        for v_key in cit.verses:
            ch_key = v_key.split(":", 1)[0]
            if ch_key not in scope:
                scope.append(ch_key)
    # Handle whole-book titles with no chapter numbers (e.g. "Galatians", "Ephesians", "James", "Jude")
    if not scope:
        from ref_parser import SCRIPTURE_CHAPTER_VERSES, normalize_book

        for part in re.split(r"[,;&]|\band\b", title):
            book = normalize_book(part.strip())
            if book and book in SCRIPTURE_CHAPTER_VERSES:
                for ch_num in sorted(SCRIPTURE_CHAPTER_VERSES[book].keys()):
                    ch_key = f"{book} {ch_num}"
                    if ch_key not in scope:
                        scope.append(ch_key)
    return scope


def parse_ntsm_chapter_html(
    html: str,
    unit_id: str,
    slug: str,
    *,
    order: int | None = None,
    fallback_title: str = "",
) -> tuple[UnitRecord, list[DocumentParagraph]]:
    """Parse one New Testament Student Manual chapter HTML into (UnitRecord, list[DocumentParagraph]).

    Design decisions (Phase 4):
    - Only content paragraphs with id="pN" outside <figure>/<aside> are indexed (skips image
      captions, video callouts, and book-intro figure outlines).
    - Commentary headings (e.g. 'Matthew 5:3–12. The Beatitudes') attach 'heading_scope' exact
      citations to the opening paragraph of that commentary block; subsequent paragraphs in the
      block retain the active heading for metadata/embedding and still extract inline/footnote refs.
    - snippet is ALWAYS "" (redistributable_text = False).
    """
    soup = BeautifulSoup(html, "lxml")

    h1 = soup.find("h1", id="title1") or soup.find("h1")
    chapter_title = clean_html_text(h1) if h1 else (fallback_title or f"Chapter {unit_id}")
    # Strip redundant "Chapter N:" prefix if present in h1
    m_ch = _CHAPTER_TITLE_RE.match(chapter_title)
    if m_ch and m_ch.group(2).strip():
        chapter_title = m_ch.group(2).strip()

    unit_order = order if order is not None else (int(unit_id) if unit_id.isdigit() else 0)
    unit_label = f"Chapter {unit_id}" if unit_id.isdigit() else unit_id
    scripture_scope = _extract_scripture_scope(chapter_title)

    unit = UnitRecord(
        source_id=NTSM_CONFIG.id,
        unit_id=unit_id,
        slug=slug,
        title=chapter_title,
        label=unit_label,
        order=unit_order,
        scripture_scope=scripture_scope,
    )

    # Map footnote base id ("note1") -> list of footnote <p> elements (if present)
    footnotes: dict[str, list[Tag]] = {}
    for note_p in soup.find_all("p", id=re.compile(r"^note\d+_p\d+$")):
        base_id = note_p["id"].split("_", 1)[0]
        footnotes.setdefault(base_id, []).append(note_p)

    root = soup.find("div", class_="body-block") or soup.find("article") or soup.body or soup

    current_section = "intro"
    current_heading = ""
    pending_heading_citations: list[CitationOccurrence] = []
    paragraphs: list[DocumentParagraph] = []
    attached_unit_scope = False

    # Prepare chapter-level unit_scope citations (attached once to opening paragraph as chapter fallback)
    unit_scope_cits: list[CitationOccurrence] = []
    if scripture_scope:
        by_book: dict[str, list[str]] = {}
        for ch_key in scripture_scope:
            b = ch_key.rsplit(" ", 1)[0]
            by_book.setdefault(b, []).append(ch_key)
        for book, ch_keys in by_book.items():
            unit_scope_cits.append(
                CitationOccurrence(
                    citation=Citation(
                        book=book,
                        raw=chapter_title,
                        chapters=tuple(ch_keys),
                        source="heading",
                    ),
                    origin="unit_scope",
                )
            )

    for el in root.find_all(["h2", "h3", "h4", "p"]):
        if _is_inside_figure_or_aside(el):
            continue

        if el.name in ("h2", "h3", "h4"):
            heading_text = clean_html_text(el)
            if not heading_text:
                continue

            if el.name == "h2":
                low = heading_text.lower()
                if low.startswith("introduction"):
                    current_section = "intro"
                    current_heading = heading_text
                    pending_heading_citations = []
                    continue
                if low.startswith("commentary"):
                    current_section = "commentary"
                    current_heading = heading_text
                    pending_heading_citations = []
                    continue
                if _STUDY_HELPS_RE.match(heading_text):
                    current_section = "study_helps"
                    current_heading = heading_text
                    pending_heading_citations = []
                    continue
                # Any other substantive h2 outside intro/study_helps
                if current_section == "intro":
                    current_section = "commentary"

            current_heading = heading_text
            pending_heading_citations = []

            # Extract scripture citations directly from commentary headings
            # (e.g., "Matthew 5:3–12. The Beatitudes", "Acts 1:4; 2:33. 'The Promise of the Father'")
            if current_section != "study_helps":
                for cit in extract_citations_from_element(el):
                    pending_heading_citations.append(
                        CitationOccurrence(citation=cit, origin="heading_scope")
                    )
            continue

        pid_attr = el.get("id") or ""
        if not re.fullmatch(r"p\d+", pid_attr):
            continue

        text = clean_html_text(el)
        if not text:
            continue

        occurrences: list[CitationOccurrence] = []

        # Attach chapter-level scope fallback to the very first paragraph of the chapter
        if not attached_unit_scope and unit_scope_cits:
            occurrences.extend(unit_scope_cits)
            attached_unit_scope = True

        # Attach heading_scope citations to the opening paragraph of each commentary block
        if pending_heading_citations:
            occurrences.extend(pending_heading_citations)
            pending_heading_citations = []

        # Inline scripture links / text references inside this paragraph
        for cit in extract_citations_from_element(el):
            occurrences.append(CitationOccurrence(citation=cit, origin="inline"))

        # Footnote references if any
        for note_a in el.select("a.note-ref"):
            target = (note_a.get("href") or "").lstrip("#")
            for note_p in footnotes.get(target, []):
                for cit in extract_citations_from_element(note_p):
                    occurrences.append(CitationOccurrence(citation=cit, origin="footnote"))

        paragraphs.append(
            DocumentParagraph(
                source_id=NTSM_CONFIG.id,
                unit_id=unit_id,
                slug=slug,
                unit_title=chapter_title,
                unit_label=unit_label,
                paragraph_id=pid_attr,
                section=current_section,
                heading=current_heading,
                text=text,
                snippet="",  # Strictly empty — redistributable_text is False
                base_url=NTSM_CONFIG.base_url,
                citations=occurrences,
            )
        )

    return unit, paragraphs


class NTSMAdapter(SourceAdapter):
    """Adapter for the New Testament Student Manual (56 chapters, Matthew–Revelation)."""

    config = NTSM_CONFIG
    default_html_dir = Path("data/raw/ntsm_html")
    default_corpus_path = Path("data/raw/ntsm_paragraphs.jsonl")

    def fetch(
        self,
        out_dir: Path | None = None,
        *,
        force: bool = False,
        delay: float = 0.15,
        slugs: list[str] | None = None,
        workers: int = 4,
    ) -> list[dict]:
        dest_dir = out_dir or self.default_html_dir
        dest_dir.mkdir(parents=True, exist_ok=True)

        toc_path = dest_dir / "toc.html"
        if force or not toc_path.exists():
            resp = requests.get(
                f"{NTSM_BASE_URL}?lang=eng",
                headers={"User-Agent": USER_AGENT},
                timeout=30,
            )
            resp.raise_for_status()
            resp.encoding = "utf-8"
            toc_html = resp.text
            toc_path.write_text(toc_html, encoding="utf-8")
        else:
            toc_html = toc_path.read_text(encoding="utf-8")

        entries = discover_ntsm_toc(toc_html)
        (dest_dir / "manifest.json").write_text(
            json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        if slugs:
            slug_set = set(slugs)
            targets = [e for e in entries if e["slug"] in slug_set or e["unit_id"] in slug_set]
        else:
            targets = entries

        def _fetch_one(entry: dict) -> tuple[str, str]:
            slug = entry["slug"]
            dest = dest_dir / f"{slug}.html"
            if dest.exists() and not force:
                return slug, "cached"
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"{NTSM_BASE_URL}/{slug}?lang=eng"
            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
                    r.raise_for_status()
                    r.encoding = "utf-8"
                    dest.write_text(r.text, encoding="utf-8")
                    if delay > 0:
                        time.sleep(delay)
                    return slug, "fetched"
                except Exception as exc:
                    last_exc = exc
                    time.sleep(1.0 * (attempt + 1))
            raise RuntimeError(f"Failed to fetch NTSM {slug} ({url}): {last_exc}")

        fetched = 0
        cached = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_fetch_one, e) for e in targets]
            for i, fut in enumerate(as_completed(futs), 1):
                _slug, status = fut.result()
                if status == "fetched":
                    fetched += 1
                else:
                    cached += 1
                if i % 15 == 0 or i == len(targets):
                    print(f"[NTSM] Progress: {i}/{len(targets)} (fetched={fetched}, cached={cached})", flush=True)

        return entries

    def parse_all(
        self,
        html_dir: Path | None = None,
    ) -> tuple[dict[str, UnitRecord], list[DocumentParagraph]]:
        src_dir = html_dir or self.default_html_dir
        manifest_path = src_dir / "manifest.json"
        if not manifest_path.exists():
            toc_path = src_dir / "toc.html"
            if not toc_path.exists():
                raise FileNotFoundError(
                    f"Missing NTSM manifest/TOC in {src_dir}. Run fetch first."
                )
            entries = discover_ntsm_toc(toc_path.read_text(encoding="utf-8"))
        else:
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))

        units: dict[str, UnitRecord] = {}
        all_paragraphs: list[DocumentParagraph] = []

        for entry in entries:
            slug = entry["slug"]
            html_path = src_dir / f"{slug}.html"
            if not html_path.exists():
                raise FileNotFoundError(
                    f"Missing cached NTSM chapter HTML: {html_path}. Run fetch first."
                )
            unit, paras = parse_ntsm_chapter_html(
                html_path.read_text(encoding="utf-8"),
                entry["unit_id"],
                slug,
                order=entry["order"],
                fallback_title=entry.get("title", ""),
            )
            units[unit.unit_id] = unit
            all_paragraphs.extend(paras)

        return units, all_paragraphs

    def format_embedding_document(self, row: dict) -> str:
        """Build synthetic metadata header + local full text for RETRIEVAL_DOCUMENT embedding."""
        from embed_corpus import compress_verse_refs

        unit_label = row.get("unit_label") or f"Chapter {row['unit_id']}"
        header_parts = [
            f"Source: {self.config.title}",
            f"{unit_label}: {row['unit_title']}",
        ]
        heading = (row.get("heading") or "").strip()
        if heading:
            header_parts.append(f"Topic: {heading}")

        refs = compress_verse_refs(
            row.get("cited_verses") or [],
            row.get("cited_chapters") or [],
        )
        if refs:
            header_parts.append(f"Verses: {refs}")

        return f"{' | '.join(header_parts)}\n{row['text']}"
