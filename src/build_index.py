"""Build data/index/jtc_index.json (and Phase 2 corpus JSONL) from cached HTML."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from parse_jtc import BASE_URL, ParagraphRecord, parse_all_chapters

DEFAULT_HTML_DIR = Path("data/raw/jtc_html")
DEFAULT_INDEX_OUT = Path("data/index/jtc_index.json")
DEFAULT_CORPUS_OUT = Path("data/raw/jtc_paragraphs.jsonl")

ORIGIN_RANK = {"inline": 0, "footnote": 1, "heading_note": 2}
SECTION_RANK = {"body": 0, "notes": 1}


def _specificity_tier(span: int) -> int:
    if span <= 1:
        return 0
    if span <= 5:
        return 1
    if span <= 15:
        return 2
    return 3


def _p_num(paragraph_id: str) -> int:
    return int(paragraph_id[1:]) if paragraph_id.startswith("p") and paragraph_id[1:].isdigit() else 0


def _hit_sort_key(hit: dict, para_meta: dict[str, dict]) -> tuple:
    p = para_meta[hit["pid"]]
    return (
        _specificity_tier(hit["span"]),
        SECTION_RANK.get(p["section"], 9),
        hit["span"],
        ORIGIN_RANK.get(hit["origin"], 9),
        p["ch"],
        _p_num(p["p"]),
    )


def _format_cite_label(book: str, raw: str) -> str:
    """Ensure the display citation includes the book name (footnotes often say '17:5, 24' or 'verses 23, 25')."""
    cleaned = raw.strip()
    lowered = cleaned.lower()
    if any(
        lowered.startswith(prefix)
        for prefix in (
            "matt", "mat.", "mt", "mark", "mrk", "mk", "luke", "luk", "lk",
            "john", "jhn", "jn", "st", "3 ne", "3ne", "3rd ne", "iii ne", "third ne",
            "joseph smith", "js",
        )
    ):
        return cleaned
    full_names = {
        "Matt": "Matthew",
        "Mark": "Mark",
        "Luke": "Luke",
        "John": "John",
        "3 Ne": "3 Nephi",
        "JS-M": "Joseph Smith—Matthew",
    }
    return f"{full_names[book]} ({cleaned})"


def build_index(
    chapters_meta: dict[int, dict[str, str]],
    paragraphs: list[ParagraphRecord],
) -> dict:
    """Build the compact Phase 1 inverted index structure."""
    # Track best hit per (key, pid) so a paragraph isn't listed twice for the same verse
    verse_hits: dict[str, dict[str, dict]] = {}
    chapter_hits: dict[str, dict[str, dict]] = {}
    referenced_pids: set[str] = set()

    para_lookup: dict[str, ParagraphRecord] = {p.pid: p for p in paragraphs}

    def record_hit(bucket: dict[str, dict[str, dict]], key: str, rec: ParagraphRecord, hit: dict) -> None:
        referenced_pids.add(rec.pid)
        per_key = bucket.setdefault(key, {})
        existing = per_key.get(rec.pid)
        if existing is None:
            per_key[rec.pid] = hit
            return
        # Keep the more specific / higher-priority occurrence for this same paragraph
        new_rank = (hit["span"], ORIGIN_RANK.get(hit["origin"], 9))
        old_rank = (existing["span"], ORIGIN_RANK.get(existing["origin"], 9))
        if new_rank < old_rank:
            per_key[rec.pid] = hit

    for rec in paragraphs:
        for occ in rec.citations:
            cit = occ.citation
            cite_label = _format_cite_label(cit.book, cit.raw)
            hit_template = {
                "pid": rec.pid,
                "match_type": "exact",
                "cite": cite_label,
                "origin": occ.origin,
                "span": cit.span_size,
            }
            if cit.verses:
                for v_key in cit.verses:
                    record_hit(verse_hits, v_key, rec, dict(hit_template))
            elif cit.chapters:
                for ch_key in cit.chapters:
                    record_hit(chapter_hits, ch_key, rec, dict(hit_template))

    # Build compact paragraphs dict containing only paragraphs referenced in the index
    paragraphs_out: dict[str, dict] = {}
    for pid in sorted(
        referenced_pids,
        key=lambda x: (para_lookup[x].chapter, _p_num(para_lookup[x].paragraph_id)),
    ):
        rec = para_lookup[pid]
        entry: dict = {
            "ch": rec.chapter,
            "p": rec.paragraph_id,
            "section": rec.section,
            "snippet": rec.snippet,
        }
        if rec.heading:
            entry["heading"] = rec.heading
        paragraphs_out[pid] = entry

    # Sort hits cleanly for each verse & chapter key
    verses_out: dict[str, list[dict]] = {}
    total_verse_links = 0
    for key in sorted(verse_hits.keys()):
        hits = sorted(
            verse_hits[key].values(),
            key=lambda h: _hit_sort_key(h, paragraphs_out),
        )
        verses_out[key] = hits
        total_verse_links += len(hits)

    chapter_refs_out: dict[str, list[dict]] = {}
    total_chapter_links = 0
    for key in sorted(chapter_hits.keys()):
        hits = sorted(
            chapter_hits[key].values(),
            key=lambda h: _hit_sort_key(h, paragraphs_out),
        )
        chapter_refs_out[key] = hits
        total_chapter_links += len(hits)

    return {
        "meta": {
            "schema_version": "1.0",
            "phase": 1,
            "source": "Jesus the Christ (James E. Talmage, 1915, public domain)",
            "base_url": BASE_URL,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stats": {
                "chapters_parsed": len(chapters_meta),
                "total_paragraphs_parsed": len(paragraphs),
                "paragraphs_indexed": len(paragraphs_out),
                "unique_verses_indexed": len(verses_out),
                "unique_chapters_indexed": len(chapter_refs_out),
                "total_verse_links": total_verse_links,
                "total_chapter_links": total_chapter_links,
            },
        },
        "chapters": {str(k): v for k, v in sorted(chapters_meta.items())},
        "paragraphs": paragraphs_out,
        "verses": verses_out,
        "chapter_refs": chapter_refs_out,
    }


def write_corpus_jsonl(paragraphs: list[ParagraphRecord], out_path: Path) -> None:
    """Write full paragraph corpus to gitignored data/raw/ for Phase 2 embedding."""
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
                "chapter": rec.chapter,
                "slug": rec.slug,
                "chapter_title": rec.chapter_title,
                "paragraph_id": rec.paragraph_id,
                "section": rec.section,
                "heading": rec.heading,
                "url": rec.url,
                "cited_verses": list(dict.fromkeys(cited_verses)),
                "cited_chapters": list(dict.fromkeys(cited_chapters)),
                "text": rec.text,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse cached Jesus the Christ HTML and build data/index/jtc_index.json."
    )
    parser.add_argument("--html-dir", type=Path, default=DEFAULT_HTML_DIR)
    parser.add_argument("--index-out", type=Path, default=DEFAULT_INDEX_OUT)
    parser.add_argument("--corpus-out", type=Path, default=DEFAULT_CORPUS_OUT)
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON (default is compact to minimize bundle size).",
    )
    args = parser.parse_args()

    chapters_meta, paragraphs = parse_all_chapters(args.html_dir)
    index_data = build_index(chapters_meta, paragraphs)

    args.index_out.parent.mkdir(parents=True, exist_ok=True)
    if args.pretty:
        json_str = json.dumps(index_data, indent=2, ensure_ascii=False)
    else:
        json_str = json.dumps(index_data, separators=(",", ":"), ensure_ascii=False)
    args.index_out.write_text(json_str, encoding="utf-8")

    write_corpus_jsonl(paragraphs, args.corpus_out)

    stats = index_data["meta"]["stats"]
    size_kb = args.index_out.stat().st_size / 1024
    print(f"Wrote {args.index_out} ({size_kb:.1f} KB)")
    print(f"Wrote {args.corpus_out} ({len(paragraphs)} paragraphs)")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
