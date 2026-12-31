"""Fast lookup engine and CLI for data/index/jtc_index.json."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from ref_parser import parse_user_query

DEFAULT_INDEX_PATH = Path("data/index/jtc_index.json")

ORIGIN_LABELS = {
    "inline": "Inline citation",
    "footnote": "Footnote citation",
    "heading_note": "Section heading",
}


@dataclass
class LookupResult:
    pid: str
    chapter: int
    chapter_title: str
    paragraph_id: str
    section: str
    heading: str
    snippet: str
    url: str
    match_type: str
    citation: str
    origin: str
    span: int
    matched_keys: list[str]
    is_chapter_fallback: bool = False


class JTCIndex:
    """In-memory lookup wrapper around jtc_index.json."""

    def __init__(self, data: dict) -> None:
        self.data = data
        self.base_url: str = data["meta"]["base_url"]
        self.chapters: dict[str, dict] = data["chapters"]
        self.paragraphs: dict[str, dict] = data["paragraphs"]
        self.verses: dict[str, list[dict]] = data["verses"]
        self.chapter_refs: dict[str, list[dict]] = data.get("chapter_refs", {})

    @classmethod
    def load(cls, path: Path = DEFAULT_INDEX_PATH) -> "JTCIndex":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def build_url(self, chapter: int, paragraph_id: str) -> str:
        slug = self.chapters[str(chapter)]["slug"]
        return f"{self.base_url}/{slug}?lang=eng&id={paragraph_id}#{paragraph_id}"

    def search(self, query: str, limit: int = 10) -> dict:
        """Query the index using a verse, range, chapter, or Gospel Library share snippet.

        Returns a dict with parsed_citations, results (list[LookupResult]), and abstained flag.
        """
        citations = parse_user_query(query)
        if not citations:
            return {
                "query": query,
                "parsed_keys": [],
                "abstained": True,
                "reason": "No supported scripture reference (Matthew, Mark, Luke, John, 3 Nephi 11–30, or Joseph Smith—Matthew) detected in query.",
                "results": [],
            }

        queried_verses: list[str] = []
        queried_chapters: list[str] = []
        for cit in citations:
            queried_verses.extend(cit.verses)
            queried_chapters.extend(cit.chapters)
        queried_verses = list(dict.fromkeys(queried_verses))
        queried_chapters = list(dict.fromkeys(queried_chapters))

        # Aggregate hits by pid (keeping best specificity & counting how many queried verses matched)
        agg: dict[str, dict] = {}

        def add_hit(pid: str, hit: dict, key: str, is_ch_fallback: bool) -> None:
            entry = agg.get(pid)
            if entry is None:
                agg[pid] = {
                    "hit": hit,
                    "keys": [key],
                    "is_ch_fallback": is_ch_fallback,
                }
                return
            if key not in entry["keys"]:
                entry["keys"].append(key)
            # Upgrade from chapter fallback to direct verse match if found
            if entry["is_ch_fallback"] and not is_ch_fallback:
                entry["hit"] = hit
                entry["is_ch_fallback"] = False
            elif entry["is_ch_fallback"] == is_ch_fallback and hit["span"] < entry["hit"]["span"]:
                entry["hit"] = hit

        # 1. Direct verse hits
        for v_key in queried_verses:
            for hit in self.verses.get(v_key, []):
                add_hit(hit["pid"], hit, v_key, is_ch_fallback=False)
            # Also include whole-chapter refs for that verse's chapter as secondary fallback
            ch_key = v_key.split(":", 1)[0]
            for hit in self.chapter_refs.get(ch_key, []):
                add_hit(hit["pid"], hit, ch_key, is_ch_fallback=True)

        # 2. Chapter-only queries (e.g., "Luke 15" or "Matt 5-7")
        for ch_key in queried_chapters:
            for hit in self.chapter_refs.get(ch_key, []):
                add_hit(hit["pid"], hit, ch_key, is_ch_fallback=False)
            # Also gather paragraphs citing verses inside that chapter
            prefix = f"{ch_key}:"
            for v_key, hits in self.verses.items():
                if v_key.startswith(prefix):
                    for hit in hits:
                        add_hit(hit["pid"], hit, v_key, is_ch_fallback=False)

        if not agg:
            all_keys = queried_verses or queried_chapters
            return {
                "query": query,
                "parsed_keys": all_keys,
                "abstained": True,
                "reason": "No direct citations found in Jesus the Christ for this reference.",
                "results": [],
            }

        def sort_key(item: tuple[str, dict]) -> tuple:
            pid, info = item
            hit = info["hit"]
            p = self.paragraphs[pid]
            span = hit["span"]
            tier = 0 if span <= 1 else (1 if span <= 5 else (2 if span <= 15 else 3))
            section_rank = 0 if p["section"] == "body" else 1
            origin_rank = {"inline": 0, "footnote": 1, "heading_note": 2}.get(hit["origin"], 9)
            p_num = int(p["p"][1:]) if p["p"].startswith("p") and p["p"][1:].isdigit() else 0
            # For multi-verse queries, prefer paragraphs matching more queried verses
            # while still honoring direct vs chapter-fallback and specificity tier.
            return (
                1 if info["is_ch_fallback"] else 0,
                -len(info["keys"]) if len(queried_verses) > 1 or queried_chapters else 0,
                tier,
                section_rank,
                span,
                origin_rank,
                p["ch"],
                p_num,
            )

        sorted_items = sorted(agg.items(), key=sort_key)[:limit]
        results: list[LookupResult] = []
        for pid, info in sorted_items:
            p = self.paragraphs[pid]
            hit = info["hit"]
            ch_num = p["ch"]
            ch_title = self.chapters[str(ch_num)]["title"]
            results.append(
                LookupResult(
                    pid=pid,
                    chapter=ch_num,
                    chapter_title=ch_title,
                    paragraph_id=p["p"],
                    section=p["section"],
                    heading=p.get("heading", ""),
                    snippet=p["snippet"],
                    url=self.build_url(ch_num, p["p"]),
                    match_type=hit["match_type"],
                    citation=hit["cite"],
                    origin=hit["origin"],
                    span=hit["span"],
                    matched_keys=info["keys"],
                    is_chapter_fallback=info["is_ch_fallback"],
                )
            )

        return {
            "query": query,
            "parsed_keys": queried_verses or queried_chapters,
            "abstained": False,
            "reason": "",
            "results": results,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Look up a Gospel scripture reference in Jesus the Christ."
    )
    parser.add_argument("query", nargs="+", help="Verse, range, chapter, or share snippet (e.g. 'John 3:16').")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    idx = JTCIndex.load(args.index)
    query_str = " ".join(args.query)
    resp = idx.search(query_str, limit=args.limit)

    if args.as_json:
        out = dict(resp)
        out["results"] = [r.__dict__ for r in resp["results"]]
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    if resp["abstained"]:
        print(f"No matches ({resp['reason']})")
        return

    keys_preview = ", ".join(resp["parsed_keys"][:5])
    if len(resp["parsed_keys"]) > 5:
        keys_preview += f" (+{len(resp['parsed_keys']) - 5} more)"
    print(f"Query: {resp['query']}  ->  [{keys_preview}]")
    print(f"Top {len(resp['results'])} match(es) in Jesus the Christ:\n")

    for rank, r in enumerate(resp["results"], 1):
        badge = "Chapter ref" if r.is_chapter_fallback else (
            "Pinpoint" if r.span == 1 else f"Range ({r.span}v)"
        )
        sec = "Notes to Chapter" if r.section == "notes" else ORIGIN_LABELS.get(r.origin, r.origin)
        print(f"{rank}. Chapter {r.chapter}: {r.chapter_title} ({r.paragraph_id})  [{badge} · {sec}]")
        if r.heading:
            print(f"   Section: {r.heading}")
        print(f"   Cited:   {r.citation}")
        print(f"   Preview: {r.snippet}")
        print(f"   Link:    {r.url}\n")


if __name__ == "__main__":
    main()
