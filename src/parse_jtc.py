"""Parse cached Jesus the Christ HTML chapters into structured paragraph records.

Extracts:
- Exact churchofjesuschrist.org paragraph IDs (p1, p2, ...)
- Section context ("body" vs "notes" for Notes to Chapter) and active subheading
- All New Testament Gospel citations from:
    1. Inline <a class="scripture-ref"> links inside paragraphs
    2. Footnotes (<a class="note-ref" href="#noteK"> -> <p id="noteK_p1">) attached to paragraphs
    3. Section-heading footnotes (<h2 id="titleN"> -> first following <p id="pM">)
    4. Regex fallback on plain text for any unlinked Gospel citations
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from ref_parser import (
    Citation,
    extract_citations_from_text,
    parse_scripture_href,
)

BASE_URL = "https://www.churchofjesuschrist.org/study/manual/jesus-the-christ"


@dataclass
class CitationOccurrence:
    """A Gospel citation attached to a specific paragraph."""

    citation: Citation
    origin: str  # "inline" | "footnote" | "heading_note"


@dataclass
class ParagraphRecord:
    """One parsed paragraph of Jesus the Christ with its Gospel citations."""

    chapter: int
    slug: str
    chapter_title: str
    paragraph_id: str  # e.g. "p12"
    section: str  # "body" | "notes"
    heading: str  # Active h2 subheading or bold note title
    text: str  # Clean full text (without footnote superscripts)
    snippet: str  # Compact preview snippet (~200 chars)
    citations: list[CitationOccurrence] = field(default_factory=list)

    @property
    def pid(self) -> str:
        return f"{self.chapter}:{self.paragraph_id}"

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.slug}?lang=eng&id={self.paragraph_id}#{self.paragraph_id}"


def clean_paragraph_text(tag: Tag) -> str:
    """Extract clean readable text from a <p> tag, omitting footnote markers."""
    cloned = copy.copy(tag)
    # Deep copy only needed if we decompose children
    soup_frag = BeautifulSoup(str(cloned), "lxml")
    for note_ref in soup_frag.select("a.note-ref"):
        note_ref.decompose()
    raw = soup_frag.get_text(" ", strip=True)
    # Normalize spaces and punctuation spacing
    raw = raw.replace("\xa0", " ")
    raw = re.sub(r"\s+", " ", raw).strip()
    raw = re.sub(r"\s+([,.;:?!\)\]\u201d\u2019])", r"\1", raw)
    raw = re.sub(r"([\(\[\u201c\u2018])\s+", r"\1", raw)
    return raw


def make_snippet(text: str, max_chars: int = 210) -> str:
    """Create a concise, word-boundary-safe preview snippet."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-—–")
    return f"{cut}…"


def _extract_citations_from_element(tag: Tag) -> list[Citation]:
    """Extract Gospel citations from <a class="scripture-ref"> links + regex fallback."""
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

    # 2. Regex fallback for any unlinked Gospel citation in text
    plain = clean_paragraph_text(tag)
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


def _extract_note_bold_title(p_tag: Tag) -> str:
    """Extract bold topic heading from a 'Notes to Chapter' paragraph if present."""
    first_strong = p_tag.find("strong")
    if first_strong is None:
        return ""
    # Only treat as note title if it appears right at the start of the paragraph
    strong_text = " ".join(first_strong.get_text(" ", strip=True).split()).rstrip(".:—– ")
    full_text = clean_paragraph_text(p_tag)
    if strong_text and full_text.startswith(strong_text):
        return strong_text
    return ""


def parse_chapter_html(html: str, chapter_num: int, slug: str) -> tuple[str, list[ParagraphRecord]]:
    """Parse one Jesus the Christ chapter HTML into (chapter_title, list[ParagraphRecord])."""
    soup = BeautifulSoup(html, "lxml")

    h1 = soup.find("h1", id="title1") or soup.find("h1")
    chapter_title = (
        " ".join(h1.get_text(" ", strip=True).replace("\xa0", " ").split())
        if h1
        else f"Chapter {chapter_num}"
    )

    # Map footnote base id ("note1") -> list of footnote <p> elements
    footnotes: dict[str, list[Tag]] = {}
    for note_p in soup.find_all("p", id=re.compile(r"^note\d+_p\d+$")):
        base_id = note_p["id"].split("_", 1)[0]
        footnotes.setdefault(base_id, []).append(note_p)

    # Walk document elements in order inside the main body block
    root = soup.find("div", class_="body-block") or soup.find("article") or soup.body or soup

    in_notes_section = False
    current_heading = ""
    pending_heading_citations: list[CitationOccurrence] = []
    paragraphs: list[ParagraphRecord] = []

    for el in root.find_all(["h2", "h3", "p"]):
        if el.name in ("h2", "h3"):
            heading_text = clean_paragraph_text(el)
            if heading_text.startswith("Notes to Chapter"):
                in_notes_section = True
                current_heading = heading_text
            else:
                current_heading = heading_text

            # Capture any footnotes attached directly to this heading (e.g. "The Beatitudes")
            # and attach them to the first paragraph of the section.
            for note_a in el.select("a.note-ref"):
                target = (note_a.get("href") or "").lstrip("#")
                for note_p in footnotes.get(target, []):
                    for cit in _extract_citations_from_element(note_p):
                        pending_heading_citations.append(
                            CitationOccurrence(citation=cit, origin="heading_note")
                        )
            continue

        # Only process content paragraphs with id="pN" (skip title_number1, noteK_p1, etc.)
        pid_attr = el.get("id") or ""
        if not re.fullmatch(r"p\d+", pid_attr):
            continue

        section = "notes" if in_notes_section else "body"
        text = clean_paragraph_text(el)
        if not text:
            continue

        heading = current_heading
        if section == "notes":
            bold_title = _extract_note_bold_title(el)
            if bold_title:
                heading = f"Notes to Chapter {chapter_num}: {bold_title}"
            elif not heading:
                heading = f"Notes to Chapter {chapter_num}"

        occurrences: list[CitationOccurrence] = []

        # Attach pending heading footnotes to the first paragraph under that heading
        if pending_heading_citations:
            occurrences.extend(pending_heading_citations)
            pending_heading_citations = []

        # Inline citations inside the paragraph itself
        for cit in _extract_citations_from_element(el):
            occurrences.append(CitationOccurrence(citation=cit, origin="inline"))

        # Footnote citations referenced by this paragraph
        for note_a in el.select("a.note-ref"):
            target = (note_a.get("href") or "").lstrip("#")
            for note_p in footnotes.get(target, []):
                for cit in _extract_citations_from_element(note_p):
                    occurrences.append(CitationOccurrence(citation=cit, origin="footnote"))

        paragraphs.append(
            ParagraphRecord(
                chapter=chapter_num,
                slug=slug,
                chapter_title=chapter_title,
                paragraph_id=pid_attr,
                section=section,
                heading=heading,
                text=text,
                snippet=make_snippet(text),
                citations=occurrences,
            )
        )

    return chapter_title, paragraphs


def parse_all_chapters(html_dir: Path) -> tuple[dict[int, dict[str, str]], list[ParagraphRecord]]:
    """Parse chapters 1..42 from html_dir."""
    chapters_meta: dict[int, dict[str, str]] = {}
    all_paragraphs: list[ParagraphRecord] = []

    for ch_num in range(1, 43):
        slug = f"chapter-{ch_num}"
        html_path = html_dir / f"{slug}.html"
        if not html_path.exists():
            raise FileNotFoundError(
                f"Missing cached chapter HTML: {html_path}. Run src/fetch_jtc.py first."
            )
        html = html_path.read_text(encoding="utf-8")
        title, paragraphs = parse_chapter_html(html, ch_num, slug)
        chapters_meta[ch_num] = {"slug": slug, "title": title}
        all_paragraphs.extend(paragraphs)

    return chapters_meta, all_paragraphs
