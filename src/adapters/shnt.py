"""Scripture Helps: New Testament (2024) source adapter.

Copyright guardrail:
- Raw HTML (data/raw/shnt_html/) and full paragraph JSONL (data/raw/shnt_paragraphs.jsonl)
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
from adapters.ntsm import _extract_scripture_scope
from ref_parser import Citation

SITE_BASE_URL = "https://www.churchofjesuschrist.org"
MANUAL_PATH = "/study/manual/scripture-helps-new-testament"
SHNT_BASE_URL = f"{SITE_BASE_URL}{MANUAL_PATH}"
USER_AGENT = "ScriptureConceptIndex/0.4 (personal study tool; polite rate-limited fetch)"

SHNT_CONFIG = SourceConfig(
    id="shnt",
    title="Scripture Helps: New Testament",
    short_title="NT Scripture Helps",
    abbrev="SHNT",
    author="The Church of Jesus Christ of Latter-day Saints",
    year=2024,
    category="manual",
    base_url=SHNT_BASE_URL,
    public_domain=False,
    redistributable_text=False,
    unit_label="Section",
    primary_sections=("commentary", "intro"),
    sections={
        "intro": "Overview",
        "commentary": "Background & Context",
    },
    secondary_section_penalty=-0.02,
    default_min_score_static=0.685,
    default_min_score_live=0.62,
)

# Matches both classic numeric IDs ("p12") and newer hash-based Church IDs ("p_eK6B8")
CONTENT_PID_RE = re.compile(r"^p(?:\d+|_[A-Za-z0-9]+)$")
_SKIP_SECTIONS_RE = re.compile(r"^(?:Learn\s+More|Media)\b", re.IGNORECASE)
_SKIP_SLUGS = {"0001-title-page", "title-page"}


def discover_shnt_toc(toc_html: str) -> list[dict]:
    """Extract ordered substantive pages (6 intro articles + 50 scripture-block helps) from SHNT TOC."""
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
        if not slug or slug in seen or slug in _SKIP_SLUGS:
            continue
        seen.add(slug)

        order = len(entries) + 1
        is_intro = slug.startswith("00-intro/")
        unit_id = f"intro-{order}" if is_intro else str(order)
        label = "Overview" if is_intro else "Scripture Helps"
        raw_title = " ".join(a.get_text(" ", strip=True).replace("\xa0", " ").split())
        entries.append(
            {
                "unit_id": unit_id,
                "order": order,
                "label": label,
                "slug": slug,
                "title": raw_title,
                "is_intro": is_intro,
                "path": path_only,
            }
        )

    return entries


def _is_excluded_ancestor(tag: Tag) -> bool:
    """Skip elements inside <footer>, <figure>, <aside>, or with figure*/aside* IDs."""
    eid = tag.get("id") or ""
    if eid.startswith(("figure", "aside")):
        return True
    for parent in tag.parents:
        if parent.name in ("footer", "figure", "aside"):
            return True
    return False


def _collect_footnotes(soup: BeautifulSoup) -> dict[str, list[Tag]]:
    """Collect footnotes from both classic noteK_pM elements and modern <footer><li> blocks."""
    footnotes: dict[str, list[Tag]] = {}

    for note_p in soup.find_all("p", id=re.compile(r"^note\d+_p\d+$")):
        base_id = note_p["id"].split("_", 1)[0]
        footnotes.setdefault(base_id, []).append(note_p)

    footer = soup.find("footer")
    if footer:
        for li in footer.find_all("li"):
            li_id = (li.get("id") or "").strip()
            if not li_id:
                marker = (li.get("data-full-marker") or "").strip().rstrip(".")
                if marker.isdigit():
                    li_id = f"note{marker}"
            if li_id and li_id not in footnotes:
                ps = li.find_all("p")
                if ps:
                    footnotes[li_id] = ps

    return footnotes


def _extract_leading_bold_term(p_tag: Tag, full_text: str) -> str:
    """Extract a glossary bold lead-in term like 'Sanhedrin.' on intro/terms pages."""
    first_strong = p_tag.find("strong")
    if first_strong is None:
        return ""
    term = " ".join(first_strong.get_text(" ", strip=True).split()).rstrip(".:—– ")
    if term and len(term) <= 60 and full_text.startswith(term):
        return term
    return ""


def parse_shnt_page_html(
    html: str,
    unit_id: str,
    slug: str,
    *,
    order: int = 0,
    unit_label: str = "Scripture Helps",
    is_intro: bool = False,
    fallback_title: str = "",
) -> tuple[UnitRecord, list[DocumentParagraph]]:
    """Parse one Scripture Helps: New Testament page into (UnitRecord, list[DocumentParagraph]).

    Handles both classic numeric IDs (p1, p2) and modern hash IDs (p_eK6B8), captures
    <p class="scripture-title"> + <h3> Q&A headings + <p class="subtitle"> parallel passages,
    skips Learn More / Media / <footer> / <figure> / <aside>, and enforces snippet="".
    """
    soup = BeautifulSoup(html, "lxml")

    h1 = soup.find("h1", id="title1") or soup.find("h1")
    page_title = clean_html_text(h1) if h1 else (fallback_title or unit_id)
    scripture_scope = [] if is_intro else _extract_scripture_scope(page_title)

    unit = UnitRecord(
        source_id=SHNT_CONFIG.id,
        unit_id=unit_id,
        slug=slug,
        title=page_title,
        label=unit_label,
        order=order,
        scripture_scope=scripture_scope,
    )

    footnotes = _collect_footnotes(soup)
    root = soup.find("div", class_="body-block") or soup.find("article") or soup.body or soup

    current_section = "intro" if is_intro else "commentary"
    current_heading = ""
    pending_scripture_label = ""
    pending_heading_citations: list[CitationOccurrence] = []
    skip_rest = False
    attached_unit_scope = False
    paragraphs: list[DocumentParagraph] = []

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
                        raw=page_title,
                        chapters=tuple(ch_keys),
                        source="heading",
                    ),
                    origin="unit_scope",
                )
            )

    for el in root.find_all(["h2", "h3", "h4", "p"]):
        if _is_excluded_ancestor(el):
            continue

        if el.name == "h2":
            h_txt = clean_html_text(el)
            if _SKIP_SECTIONS_RE.match(h_txt):
                skip_rest = True
                continue
            skip_rest = False
            if h_txt.lower().startswith("background"):
                current_section = "commentary"
            current_heading = ""
            pending_scripture_label = ""
            pending_heading_citations = []
            continue

        if skip_rest:
            continue

        classes = set(el.get("class") or [])

        # Eyebrow scripture reference immediately preceding an <h3> question heading
        if el.name == "p" and "scripture-title" in classes:
            pending_scripture_label = clean_html_text(el)
            pending_heading_citations = [
                CitationOccurrence(citation=cit, origin="heading_scope")
                for cit in extract_citations_from_element(el)
            ]
            continue

        # Q&A heading (e.g., "What are the Beatitudes?")
        if el.name in ("h3", "h4"):
            q_txt = clean_html_text(el)
            if pending_scripture_label and q_txt:
                current_heading = f"{pending_scripture_label} · {q_txt}"
            else:
                current_heading = q_txt or pending_scripture_label
            pending_scripture_label = ""
            for cit in extract_citations_from_element(el):
                pending_heading_citations.append(
                    CitationOccurrence(citation=cit, origin="heading_scope")
                )
            continue

        # Optional parallel-passage subtitle (e.g., "(Compare to Luke 6:20–26.)")
        if el.name == "p" and "subtitle" in classes:
            for cit in extract_citations_from_element(el):
                pending_heading_citations.append(
                    CitationOccurrence(citation=cit, origin="heading_scope")
                )
            continue

        pid_attr = el.get("id") or ""
        if not CONTENT_PID_RE.fullmatch(pid_attr):
            continue

        text = clean_html_text(el)
        if not text:
            continue

        heading = current_heading
        if not heading and is_intro:
            term = _extract_leading_bold_term(el, text)
            if term:
                heading = term

        occurrences: list[CitationOccurrence] = []

        if not attached_unit_scope and unit_scope_cits:
            occurrences.extend(unit_scope_cits)
            attached_unit_scope = True

        if pending_heading_citations:
            occurrences.extend(pending_heading_citations)
            pending_heading_citations = []

        for cit in extract_citations_from_element(el):
            occurrences.append(CitationOccurrence(citation=cit, origin="inline"))

        for note_a in el.select("a.note-ref"):
            target = (note_a.get("href") or "").lstrip("#")
            for note_p in footnotes.get(target, []):
                for cit in extract_citations_from_element(note_p):
                    occurrences.append(CitationOccurrence(citation=cit, origin="footnote"))

        paragraphs.append(
            DocumentParagraph(
                source_id=SHNT_CONFIG.id,
                unit_id=unit_id,
                slug=slug,
                unit_title=page_title,
                unit_label=unit_label,
                paragraph_id=pid_attr,
                section=current_section,
                heading=heading,
                text=text,
                snippet="",  # Strictly empty — redistributable_text is False
                base_url=SHNT_CONFIG.base_url,
                citations=occurrences,
            )
        )

    return unit, paragraphs


class SHNTAdapter(SourceAdapter):
    """Adapter for Scripture Helps: New Testament (6 overview pages + 50 scripture-block helps)."""

    config = SHNT_CONFIG
    default_html_dir = Path("data/raw/shnt_html")
    default_corpus_path = Path("data/raw/shnt_paragraphs.jsonl")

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
                f"{SHNT_BASE_URL}?lang=eng",
                headers={"User-Agent": USER_AGENT},
                timeout=30,
            )
            resp.raise_for_status()
            resp.encoding = "utf-8"
            toc_html = resp.text
            toc_path.write_text(toc_html, encoding="utf-8")
        else:
            toc_html = toc_path.read_text(encoding="utf-8")

        entries = discover_shnt_toc(toc_html)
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
            url = f"{SHNT_BASE_URL}/{slug}?lang=eng"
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
            raise RuntimeError(f"Failed to fetch SHNT {slug} ({url}): {last_exc}")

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
                    print(f"[SHNT] Progress: {i}/{len(targets)} (fetched={fetched}, cached={cached})", flush=True)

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
                    f"Missing SHNT manifest/TOC in {src_dir}. Run fetch first."
                )
            entries = discover_shnt_toc(toc_path.read_text(encoding="utf-8"))
        else:
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))

        units: dict[str, UnitRecord] = {}
        all_paragraphs: list[DocumentParagraph] = []

        for entry in entries:
            slug = entry["slug"]
            html_path = src_dir / f"{slug}.html"
            if not html_path.exists():
                raise FileNotFoundError(
                    f"Missing cached SHNT HTML: {html_path}. Run fetch first."
                )
            unit, paras = parse_shnt_page_html(
                html_path.read_text(encoding="utf-8"),
                entry["unit_id"],
                slug,
                order=entry["order"],
                unit_label=entry.get("label", "Scripture Helps"),
                is_intro=bool(entry.get("is_intro")),
                fallback_title=entry.get("title", ""),
            )
            units[unit.unit_id] = unit
            all_paragraphs.extend(paras)

        return units, all_paragraphs

    def format_embedding_document(self, row: dict) -> str:
        """Build synthetic metadata header + local full text for RETRIEVAL_DOCUMENT embedding."""
        from embed_corpus import compress_verse_refs

        unit_label = row.get("unit_label") or "Scripture Helps"
        header_parts = [
            f"Source: {self.config.title}",
            f"{unit_label}: {row['unit_title']}",
        ]
        heading = (row.get("heading") or "").strip()
        if heading:
            header_parts.append(f"Question/Topic: {heading}")

        refs = compress_verse_refs(
            row.get("cited_verses") or [],
            row.get("cited_chapters") or [],
        )
        if refs:
            header_parts.append(f"Verses: {refs}")

        return f"{' | '.join(header_parts)}\n{row['text']}"
