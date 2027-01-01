"""Parse cached scripture chapter HTML into clean verse records (data/raw/scriptures.jsonl).

Validates exact verse counts against ref_parser.SCRIPTURE_CHAPTER_VERSES (4,363 verses total).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from fetch_scriptures import BOOK_URL_PARTS, iter_chapter_targets
from ref_parser import BOOK_FULL_NAME, SCRIPTURE_CHAPTER_VERSES

DEFAULT_HTML_DIR = Path("data/raw/scriptures_html")
DEFAULT_OUT_PATH = Path("data/raw/scriptures.jsonl")


@dataclass
class VerseRecord:
    key: str  # e.g. "Matt 5:3"
    book: str  # e.g. "Matt"
    book_full: str  # e.g. "Matthew"
    chapter: int
    verse: int
    chapter_summary: str
    text: str


def _clean_text(raw: str) -> str:
    text = raw.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:?!\)\]\u201d\u2019])", r"\1", text)
    text = re.sub(r"([\(\[\u201c\u2018])\s+", r"\1", text)
    return text


def clean_verse_tag(tag: Tag) -> tuple[int | None, str]:
    """Extract (verse_number, clean_text) from a <p class='verse'> element."""
    frag = BeautifulSoup(str(tag), "lxml")
    p = frag.find("p") or frag

    verse_num: int | None = None
    vnum_span = p.find("span", class_="verse-number")
    if vnum_span is not None:
        m = re.search(r"\d+", vnum_span.get_text())
        if m:
            verse_num = int(m.group(0))
        vnum_span.decompose()

    if verse_num is None:
        pid = tag.get("id") or ""
        m = re.fullmatch(r"p(\d+)", pid)
        if m:
            verse_num = int(m.group(1))

    # Remove footnote marker superscripts while keeping the linked scripture words
    for sup in p.select("sup.marker, sup"):
        sup.decompose()

    text = _clean_text(p.get_text(""))
    return verse_num, text


def parse_chapter_html(html: str, book: str, chapter: int) -> list[VerseRecord]:
    """Parse one cached scripture chapter HTML into ordered VerseRecords."""
    soup = BeautifulSoup(html, "lxml")

    summary_el = soup.find("p", class_="study-summary")
    chapter_summary = ""
    if summary_el is not None:
        s_frag = BeautifulSoup(str(summary_el), "lxml")
        for sup in s_frag.select("sup.marker, sup"):
            sup.decompose()
        chapter_summary = _clean_text(s_frag.get_text(""))

    book_full = BOOK_FULL_NAME[book]
    expected_count = SCRIPTURE_CHAPTER_VERSES[book][chapter]
    by_verse: dict[int, VerseRecord] = {}

    for p_tag in soup.find_all("p", class_="verse"):
        v_num, v_text = clean_verse_tag(p_tag)
        if v_num is None or not v_text:
            continue
        if 1 <= v_num <= expected_count and v_num not in by_verse:
            by_verse[v_num] = VerseRecord(
                key=f"{book} {chapter}:{v_num}",
                book=book,
                book_full=book_full,
                chapter=chapter,
                verse=v_num,
                chapter_summary=chapter_summary,
                text=v_text,
            )

    missing = [v for v in range(1, expected_count + 1) if v not in by_verse]
    if missing:
        raise ValueError(
            f"{book} {chapter}: expected {expected_count} verses, missing {missing[:10]}"
        )

    return [by_verse[v] for v in range(1, expected_count + 1)]


def parse_all_scriptures(html_dir: Path) -> list[VerseRecord]:
    """Parse all supported cached scripture chapters and return all VerseRecords."""
    targets = iter_chapter_targets()
    records: list[VerseRecord] = []
    for book, _vol_slug, book_slug, ch_num in targets:
        html_path = html_dir / book_slug / f"chapter-{ch_num}.html"
        if not html_path.exists():
            raise FileNotFoundError(
                f"Missing cached scripture HTML: {html_path}. Run src/fetch_scriptures.py first."
            )
        html = html_path.read_text(encoding="utf-8")
        records.extend(parse_chapter_html(html, book, ch_num))

    expected_total = sum(sum(chs.values()) for chs in SCRIPTURE_CHAPTER_VERSES.values())
    if len(records) != expected_total:
        raise ValueError(f"Expected {expected_total} verses total, parsed {len(records)}")
    return records


def write_scriptures_jsonl(records: list[VerseRecord], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(
                json.dumps(
                    {
                        "key": rec.key,
                        "book": rec.book,
                        "book_full": rec.book_full,
                        "chapter": rec.chapter,
                        "verse": rec.verse,
                        "chapter_summary": rec.chapter_summary,
                        "text": rec.text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse cached scripture HTML into data/raw/scriptures.jsonl."
    )
    parser.add_argument("--html-dir", type=Path, default=DEFAULT_HTML_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    records = parse_all_scriptures(args.html_dir)
    write_scriptures_jsonl(records, args.out)
    print(f"Wrote {args.out} ({len(records)} verses across {len(iter_chapter_targets())} chapters)")


if __name__ == "__main__":
    main()
