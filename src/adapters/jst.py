"""Joseph Smith Translation (JST) Appendix source adapter.

Covers all 108 chapter excerpt pages (80 New Testament + 28 Old Testament) from
https://www.churchofjesuschrist.org/study/scriptures/jst?lang=eng.

Key design details:
- Maps each JST excerpt block's 'Compare <a class="scripture-ref">' KJV links directly to the
  corresponding KJV verse(s):
    * When a JST block has the exact same verse count as its 'Compare' KJV range (e.g.,
      JST Matt 5:21 <-> Matt 5:19, or JST John 1:1–34 <-> John 1:1–34), each JST verse gets a
      pinpoint 1-to-1 citation to its KJV counterpart.
    * When verse counts diverge (inserted/reordered JST verses), the opening paragraph of the
      excerpt block receives the 'Compare' heading_scope citation.
- Includes the Church <p class="study-intro"> summary in local-only embedding text so semantic
  search captures doctrinal summaries alongside restored verse wording.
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
)
from ref_parser import Citation, parse_scripture_href

SITE_BASE_URL = "https://www.churchofjesuschrist.org"
JST_PATH = "/study/scriptures/jst"
JST_BASE_URL = f"{SITE_BASE_URL}{JST_PATH}"
USER_AGENT = "ScriptureConceptIndex/0.4 (personal study tool; polite rate-limited fetch)"

JST_CONFIG = SourceConfig(
    id="jst",
    title="Joseph Smith Translation",
    short_title="JST Appendix",
    abbrev="JST",
    author="Joseph Smith",
    year=1833,
    category="scripture",
    base_url=JST_BASE_URL,
    public_domain=False,
    redistributable_text=False,
    unit_label="JST",
    primary_sections=("verse",),
    sections={"verse": "JST Excerpt"},
    secondary_section_penalty=-0.02,
    default_min_score_static=0.685,
    default_min_score_live=0.62,
)

CONTENT_PID_RE = re.compile(r"^p(?:\d+|_[A-Za-z0-9]+)$")
_JST_PREFIX_RE = re.compile(r"^JST,\s*", re.IGNORECASE)


def _clean_jst_verse_text(tag: Tag) -> str:
    """Clean a JST <p class='verse'> tag, stripping verse-number spans, page-breaks, and footnote markers."""
    frag = BeautifulSoup(str(tag), "lxml")
    for sel in ("span.verse-number", "span.page-break", "a.note-ref", "sup.marker"):
        for el in frag.select(sel):
            el.decompose()
    raw = frag.get_text(" ", strip=True)
    raw = raw.replace("\xa0", " ")
    raw = re.sub(r"\s+", " ", raw).strip()
    raw = re.sub(r"\s+([,.;:?!\)\]\u201d\u2019])", r"\1", raw)
    raw = re.sub(r"([\(\[\u201c\u2018])\s+", r"\1", raw)
    return raw


def _extract_href_citations(tag: Tag) -> list[Citation]:
    """Extract ONLY structured <a class='scripture-ref'> citations (avoids misreading JST verse nums as KJV)."""
    cits: list[Citation] = []
    seen: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
    for a in tag.select("a.scripture-ref"):
        href = a.get("href") or ""
        anchor_text = " ".join(a.get_text(" ", strip=True).replace("\xa0", " ").split())
        cit = parse_scripture_href(href, anchor_text)
        if cit is not None:
            sig = (cit.book, cit.verses, cit.chapters)
            if sig not in seen:
                seen.add(sig)
                cits.append(cit)
    return cits


def discover_jst_toc(toc_html: str) -> list[dict]:
    """Extract ordered JST chapter excerpt pages from the JST Appendix TOC HTML."""
    soup = BeautifulSoup(toc_html, "lxml")
    prefix = f"{JST_PATH}/"
    seen: set[str] = set()
    entries: list[dict] = []

    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not href.startswith(prefix):
            continue
        path_only = href.split("?", 1)[0].split("#", 1)[0].rstrip("/")
        slug = path_only[len(prefix) :]
        # Skip 'introduction' and book-level 'Contents' folders (no '/')
        if not slug or "/" not in slug or slug in seen:
            continue
        seen.add(slug)

        order = len(entries) + 1
        # Turn "jst-matt/5" -> unit_id "matt-5"
        unit_id = slug.removeprefix("jst-").replace("/", "-")

        # Extract clean title like "Matthew 5" from the first <p class="title"> or heading inside <a>
        title_el = a.find(class_=re.compile(r"title"))
        raw_title = (
            " ".join(title_el.get_text(" ", strip=True).replace("\xa0", " ").split())
            if title_el
            else " ".join(a.get_text(" ", strip=True).replace("\xa0", " ").split())
        )
        # Fallback: split before description if title_el wasn't found
        m_jst = re.match(r"^(JST,\s*[123]?\s*[A-Za-z]+\s+\d+(?:[–\-]\d+)?)", raw_title)
        if m_jst:
            clean_title = _JST_PREFIX_RE.sub("", m_jst.group(1)).strip()
        else:
            clean_title = _JST_PREFIX_RE.sub("", raw_title).strip()

        entries.append(
            {
                "unit_id": unit_id,
                "order": order,
                "label": "JST",
                "slug": slug,
                "title": clean_title,
                "path": path_only,
            }
        )

    return entries


def parse_jst_page_html(
    html: str,
    unit_id: str,
    slug: str,
    *,
    order: int = 0,
    fallback_title: str = "",
) -> tuple[UnitRecord, list[DocumentParagraph]]:
    """Parse one JST chapter excerpt page into (UnitRecord, list[DocumentParagraph])."""
    soup = BeautifulSoup(html, "lxml")

    # Derive clean chapter title from fallback_title or first <h2>
    page_title = fallback_title
    if not page_title:
        first_h2 = soup.find("h2")
        if first_h2:
            raw = clean_html_text(first_h2).split(".", 1)[0]
            page_title = _JST_PREFIX_RE.sub("", raw).strip()
        else:
            page_title = unit_id

    unit = UnitRecord(
        source_id=JST_CONFIG.id,
        unit_id=unit_id,
        slug=slug,
        title=page_title,
        label="JST",
        order=order,
        author=JST_CONFIG.author,
    )

    root = soup.find("div", class_="body-block") or soup.find("article") or soup.body or soup

    # Group elements into excerpt blocks bounded by <h2> headings
    blocks: list[dict] = []
    current_block: dict | None = None

    for el in root.find_all(["h2", "h3", "p"]):
        if any(parent.name in ("footer", "figure", "aside") for parent in el.parents):
            continue

        if el.name in ("h2", "h3"):
            heading_text = clean_html_text(el)
            if not heading_text:
                continue
            compare_cits = _extract_href_citations(el)
            current_block = {
                "heading": heading_text,
                "compare_cits": compare_cits,
                "intro": "",
                "paras": [],
            }
            blocks.append(current_block)
            continue

        classes = set(el.get("class") or [])
        if "study-intro" in classes or "study-summary" in classes:
            intro_txt = clean_html_text(el)
            if current_block is not None and intro_txt:
                current_block["intro"] = (
                    f"{current_block['intro']} {intro_txt}".strip()
                    if current_block["intro"]
                    else intro_txt
                )
            continue

        pid_attr = el.get("id") or ""
        if not CONTENT_PID_RE.fullmatch(pid_attr):
            continue

        text = _clean_jst_verse_text(el) if "verse" in classes else clean_html_text(el)
        if not text:
            continue

        if current_block is None:
            current_block = {
                "heading": f"JST, {page_title}",
                "compare_cits": [],
                "intro": "",
                "paras": [],
            }
            blocks.append(current_block)

        current_block["paras"].append((pid_attr, text, _extract_href_citations(el)))

    paragraphs: list[DocumentParagraph] = []
    for blk in blocks:
        blk_paras = blk["paras"]
        if not blk_paras:
            continue

        heading = blk["heading"]
        intro = blk["intro"]
        compare_cits: list[Citation] = blk["compare_cits"]

        # Flatten all KJV compare verses to test for exact 1-to-1 alignment with JST verses
        flat_compare_verses: list[tuple[str, str]] = []
        for c in compare_cits:
            for v_key in c.verses:
                flat_compare_verses.append((c.book, v_key))
        has_chapter_only = any(c.is_chapter_only for c in compare_cits)
        aligned_1to1 = (
            not has_chapter_only
            and len(flat_compare_verses) > 0
            and len(flat_compare_verses) == len(blk_paras)
        )

        for idx, (pid_attr, text, inline_cits) in enumerate(blk_paras):
            occurrences: list[CitationOccurrence] = []

            if aligned_1to1:
                book, v_key = flat_compare_verses[idx]
                occurrences.append(
                    CitationOccurrence(
                        citation=Citation(
                            book=book,
                            raw=v_key,
                            verses=(v_key,),
                            source="href",
                        ),
                        origin="heading_scope",
                    )
                )
            elif idx == 0 and compare_cits:
                for cit in compare_cits:
                    occurrences.append(
                        CitationOccurrence(citation=cit, origin="heading_scope")
                    )

            for cit in inline_cits:
                occurrences.append(CitationOccurrence(citation=cit, origin="inline"))

            # Include study-intro summary in local-only text for richer semantic embedding
            local_text = f"{text}\n(Summary: {intro})" if (intro and idx == 0) else text

            paragraphs.append(
                DocumentParagraph(
                    source_id=JST_CONFIG.id,
                    unit_id=unit_id,
                    slug=slug,
                    unit_title=page_title,
                    unit_label="JST",
                    paragraph_id=pid_attr,
                    section="verse",
                    heading=heading,
                    text=local_text,
                    snippet="",  # Strictly empty — redistributable_text is False
                    base_url=JST_CONFIG.base_url,
                    citations=occurrences,
                )
            )

    return unit, paragraphs


class JSTAdapter(SourceAdapter):
    """Adapter for the Joseph Smith Translation Appendix (108 chapter pages)."""

    config = JST_CONFIG
    default_html_dir = Path("data/raw/jst_html")
    default_corpus_path = Path("data/raw/jst_paragraphs.jsonl")

    def fetch(
        self,
        out_dir: Path | None = None,
        *,
        force: bool = False,
        delay: float = 0.12,
        slugs: list[str] | None = None,
        workers: int = 6,
    ) -> list[dict]:
        dest_dir = out_dir or self.default_html_dir
        dest_dir.mkdir(parents=True, exist_ok=True)

        toc_path = dest_dir / "toc.html"
        if force or not toc_path.exists():
            resp = requests.get(
                f"{JST_BASE_URL}?lang=eng",
                headers={"User-Agent": USER_AGENT},
                timeout=30,
            )
            resp.raise_for_status()
            resp.encoding = "utf-8"
            toc_html = resp.text
            toc_path.write_text(toc_html, encoding="utf-8")
        else:
            toc_html = toc_path.read_text(encoding="utf-8")

        entries = discover_jst_toc(toc_html)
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
            url = f"{JST_BASE_URL}/{slug}?lang=eng"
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
            raise RuntimeError(f"Failed to fetch JST {slug} ({url}): {last_exc}")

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
                if i % 25 == 0 or i == len(targets):
                    print(f"[JST] Progress: {i}/{len(targets)} (fetched={fetched}, cached={cached})", flush=True)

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
                raise FileNotFoundError(f"Missing JST manifest/TOC in {src_dir}. Run fetch first.")
            entries = discover_jst_toc(toc_path.read_text(encoding="utf-8"))
        else:
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))

        units: dict[str, UnitRecord] = {}
        all_paragraphs: list[DocumentParagraph] = []

        for entry in entries:
            slug = entry["slug"]
            html_path = src_dir / f"{slug}.html"
            if not html_path.exists():
                raise FileNotFoundError(f"Missing cached JST HTML: {html_path}. Run fetch first.")
            unit, paras = parse_jst_page_html(
                html_path.read_text(encoding="utf-8"),
                entry["unit_id"],
                slug,
                order=entry["order"],
                fallback_title=entry.get("title", ""),
            )
            # Only register units that actually have indexable paragraphs
            if paras:
                units[unit.unit_id] = unit
                all_paragraphs.extend(paras)

        return units, all_paragraphs

    def format_embedding_document(self, row: dict) -> str:
        """Build synthetic metadata header + local full JST text for RETRIEVAL_DOCUMENT embedding."""
        from embed_corpus import compress_verse_refs

        header_parts = [
            f"Source: {self.config.title}",
            f"JST, {row['unit_title']}",
        ]
        heading = (row.get("heading") or "").strip()
        if heading:
            header_parts.append(f"Passage: {heading}")

        refs = compress_verse_refs(
            row.get("cited_verses") or [],
            row.get("cited_chapters") or [],
        )
        if refs:
            header_parts.append(f"Compare Verses: {refs}")

        return f"{' | '.join(header_parts)}\n{row['text']}"
