"""Fast lookup engine and CLI for data/index/jtc_index.json (Phase 1 exact + Phase 2 hybrid)."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

from hybrid import hybrid_rank_score
from ref_parser import parse_user_query

DEFAULT_INDEX_PATH = Path("data/index/jtc_index.json")

ORIGIN_LABELS = {
    "inline": "Inline citation",
    "footnote": "Footnote citation",
    "heading_note": "Section heading",
    "semantic": "Semantic similarity",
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
    match_type: str  # "exact" | "conceptual"
    citation: str
    origin: str
    span: int
    matched_keys: list[str]
    is_chapter_fallback: bool = False
    score: float | None = None
    paragraph_ids: list[str] | None = None
    paragraph_range: str = ""
    merged_match_types: list[str] | None = None
    conceptual_score: float | None = None

    def __post_init__(self) -> None:
        if self.paragraph_ids is None:
            self.paragraph_ids = [self.paragraph_id]
        if not self.paragraph_range:
            self.paragraph_range = self.paragraph_id
        if self.merged_match_types is None:
            self.merged_match_types = [self.match_type]
        if self.conceptual_score is None and self.match_type == "conceptual":
            self.conceptual_score = self.score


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

    def build_url(
        self,
        chapter: int,
        paragraph_id: str,
        end_paragraph_id: str | None = None,
        id_spec: str | None = None,
    ) -> str:
        slug = self.chapters[str(chapter)]["slug"]
        if id_spec:
            return f"{self.base_url}/{slug}?lang=eng&id={id_spec}#{paragraph_id}"
        if end_paragraph_id and end_paragraph_id != paragraph_id:
            return f"{self.base_url}/{slug}?lang=eng&id={paragraph_id}-{end_paragraph_id}#{paragraph_id}"
        return f"{self.base_url}/{slug}?lang=eng&id={paragraph_id}#{paragraph_id}"

    @staticmethod
    def _p_num(paragraph_id: str) -> int:
        return int(paragraph_id[1:]) if paragraph_id.startswith("p") and paragraph_id[1:].isdigit() else 0

    @staticmethod
    def _format_paragraph_cluster(
        p_nums: list[int],
        *,
        max_listed_segments: int = 3,
    ) -> tuple[str, str, str]:
        """Format sorted paragraph numbers into (display_label, url_id_spec, anchor_pid).

        Compresses consecutive runs (e.g. p21–p23), lists up to max_listed_segments
        comma-separated segments (e.g. 'p19, p21–p23' -> id=p19%2Cp21-p23#p19),
        and collapses into a full range (e.g. 'p8–p17') when more segments occur.
        """
        segs: list[tuple[int, int]] = []
        start = prev = p_nums[0]
        for n in p_nums[1:]:
            if n == prev + 1:
                prev = n
            else:
                segs.append((start, prev))
                start = prev = n
        segs.append((start, prev))

        first_pid = f"p{p_nums[0]}"
        if len(segs) > max_listed_segments:
            lo, hi = p_nums[0], p_nums[-1]
            return f"p{lo}–p{hi}", f"p{lo}-p{hi}", first_pid

        disp = ", ".join(f"p{a}" if a == b else f"p{a}–p{b}" for a, b in segs)
        url_spec = "%2C".join(f"p{a}" if a == b else f"p{a}-p{b}" for a, b in segs)
        return disp, url_spec, first_pid

    def _merge_adjacent_body_results(
        self,
        results: list[LookupResult],
        *,
        max_gap: int = 3,
        max_span: int = 10,
        max_listed_segments: int = 3,
    ) -> list[LookupResult]:
        """Cluster nearby body paragraphs in the same chapter into concise passage cards.

        Close-paragraph rules:
        - Same chapter, both in section == 'body' (Notes-to-Chapter are never merged)
        - Gap between consecutive matched paragraphs <= max_gap (default 3 -> up to 2 skipped)
        - Total cluster span (last - first) <= max_span (default 10)
        - When gap > 1, subheadings must match (unless one heading is empty)
        - Up to max_listed_segments (default 3) segments are listed ('p11, p14, p17' or
          'p19, p21–p23'); beyond that, collapses cleanly to a range ('p8–p17').
        """
        if len(results) <= 1:
            return results

        indexed = list(enumerate(results))
        body_by_ch: dict[int, list[tuple[int, LookupResult]]] = {}
        final_ranked: list[tuple[int, LookupResult]] = []

        for orig_rank, r in indexed:
            if r.section == "body" and self._p_num(r.paragraph_id) > 0:
                body_by_ch.setdefault(r.chapter, []).append((orig_rank, r))
            else:
                final_ranked.append((orig_rank, r))

        for ch_num, items in body_by_ch.items():
            items.sort(key=lambda pair: self._p_num(pair[1].paragraph_id))
            clusters: list[list[tuple[int, LookupResult]]] = []
            for pair in items:
                p_n = self._p_num(pair[1].paragraph_id)
                if clusters:
                    cur = clusters[-1]
                    prev_r = cur[-1][1]
                    prev_n = self._p_num(prev_r.paragraph_id)
                    first_n = self._p_num(cur[0][1].paragraph_id)
                    gap = p_n - prev_n
                    span = p_n - first_n
                    same_heading = (
                        not prev_r.heading
                        or not pair[1].heading
                        or prev_r.heading == pair[1].heading
                    )
                    if gap <= max_gap and span <= max_span and (gap == 1 or same_heading):
                        cur.append(pair)
                        continue
                clusters.append([pair])

            for run in clusters:
                if len(run) == 1:
                    final_ranked.append(run[0])
                    continue

                best_rank, best = min(run, key=lambda pair: pair[0])
                p_nums = [self._p_num(r.paragraph_id) for _, r in run]
                p_ids = [r.paragraph_id for _, r in run]
                p_range, url_spec, anchor_pid = self._format_paragraph_cluster(
                    p_nums,
                    max_listed_segments=max_listed_segments,
                )

                heading = best.heading or next((r.heading for _, r in run if r.heading), "")
                exact_items = [r for _, r in run if r.match_type == "exact"]
                conc_items = [r for _, r in run if r.match_type == "conceptual"]

                merged_types: list[str] = []
                if exact_items:
                    merged_types.append("exact")
                if conc_items:
                    merged_types.append("conceptual")

                citations = list(dict.fromkeys(r.citation for r in exact_items if r.citation))
                merged_keys = list(dict.fromkeys(k for _, r in run for k in r.matched_keys))
                best_conc_score = max(
                    (r.score for r in conc_items if r.score is not None),
                    default=None,
                )
                primary_exact = min(
                    exact_items,
                    key=lambda r: (1 if r.is_chapter_fallback else 0, r.span or 999),
                ) if exact_items else None

                merged = LookupResult(
                    pid=best.pid,
                    chapter=ch_num,
                    chapter_title=best.chapter_title,
                    paragraph_id=best.paragraph_id,
                    section="body",
                    heading=heading,
                    snippet=best.snippet,
                    url=self.build_url(ch_num, anchor_pid, id_spec=url_spec),
                    match_type=best.match_type,
                    citation="; ".join(citations) if citations else best.citation,
                    origin=primary_exact.origin if primary_exact else best.origin,
                    span=primary_exact.span if primary_exact else best.span,
                    matched_keys=merged_keys,
                    is_chapter_fallback=all(r.is_chapter_fallback for r in exact_items) if exact_items and not conc_items else False,
                    score=best.score,
                    paragraph_ids=p_ids,
                    paragraph_range=p_range,
                    merged_match_types=merged_types,
                    conceptual_score=best_conc_score,
                )
                final_ranked.append((best_rank, merged))

        final_ranked.sort(key=lambda pair: pair[0])
        return [r for _, r in final_ranked]

    def search(self, query: str, limit: int = 10, match_type: str = "all") -> dict:
        """Query the index using a verse, range, chapter, or Gospel Library share snippet.

        match_type: "all" (default), "exact", or "conceptual".
        Returns a dict with parsed_keys, results (list[LookupResult]), and abstained flag.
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

        # Tier ordering:
        #   0 = direct verse match (exact or conceptual; ranked by hybrid_rank_score when scored)
        #   1 = unscored conceptual match (fallback when exact hits have no semantic score)
        #   2 = whole-chapter reference fallback
        agg: dict[str, dict] = {}

        def _hit_tier(hit: dict, is_ch_fallback: bool) -> int:
            if is_ch_fallback:
                return 2
            return 1 if hit.get("match_type") == "conceptual" else 0

        def add_hit(pid: str, hit: dict, key: str, is_ch_fallback: bool) -> None:
            h_type = hit.get("match_type", "exact")
            if match_type != "all" and h_type != match_type:
                return
            tier = _hit_tier(hit, is_ch_fallback)
            score = hit.get("score")
            p_sec = self.paragraphs[pid]["section"]
            h_score = hybrid_rank_score(hit, p_sec) if (score is not None and not is_ch_fallback) else None

            entry = agg.get(pid)
            if entry is None:
                agg[pid] = {
                    "hit": hit,
                    "tier": tier,
                    "keys": [key],
                    "is_ch_fallback": is_ch_fallback,
                    "max_score": score if score is not None else 0.0,
                    "max_hybrid": h_score,
                }
                return

            if key not in entry["keys"]:
                entry["keys"].append(key)
            if score is not None and score > entry["max_score"]:
                entry["max_score"] = score
            if h_score is not None and (entry["max_hybrid"] is None or h_score > entry["max_hybrid"]):
                entry["max_hybrid"] = h_score

            # Always prefer exact match metadata over conceptual/fallback for display when both occur
            if tier < entry["tier"]:
                entry["hit"] = hit
                entry["tier"] = tier
                entry["is_ch_fallback"] = is_ch_fallback
            elif tier == entry["tier"]:
                if tier == 1:
                    if (score or 0.0) > (entry["hit"].get("score") or 0.0):
                        entry["hit"] = hit
                else:
                    if hit.get("span", 999) < entry["hit"].get("span", 999):
                        entry["hit"] = hit

        # 1. Direct verse hits (exact + conceptual)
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
                "reason": "No direct citations or high-confidence conceptual matches found in Jesus the Christ for this reference.",
                "results": [],
            }

        is_multi = len(queried_verses) > 1 or bool(queried_chapters)
        # Use unified hybrid score re-ranking when non-fallback hits carry semantic scores
        use_hybrid_rerank = any(
            not info["is_ch_fallback"] and info["max_hybrid"] is not None and info["tier"] == 0
            for info in agg.values()
        )

        def sort_key(item: tuple[str, dict]) -> tuple:
            pid, info = item
            hit = info["hit"]
            p = self.paragraphs[pid]
            tier = info["tier"]
            section_rank = 0 if p["section"] == "body" else 1
            p_num = int(p["p"][1:]) if p["p"].startswith("p") and p["p"][1:].isdigit() else 0

            if use_hybrid_rerank and not info["is_ch_fallback"] and info["max_hybrid"] is not None:
                multi_bonus = 0.025 * math.log1p(len(info["keys"]) - 1) if is_multi else 0.0
                return (
                    0,
                    -round(info["max_hybrid"] + multi_bonus, 4),
                    0 if hit.get("match_type") != "conceptual" else 1,
                    -len(info["keys"]) if is_multi else 0,
                    section_rank,
                    0,
                    p["ch"],
                    p_num,
                )

            if tier == 1:
                base_score = info["max_score"]
                multi_bonus = 0.025 * math.log1p(len(info["keys"]) - 1) if is_multi else 0.0
                return (
                    1,
                    -round(base_score + multi_bonus, 4),
                    -len(info["keys"]) if is_multi else 0,
                    section_rank,
                    0,
                    0,
                    p["ch"],
                    p_num,
                )

            span = hit.get("span", 999)
            spec_tier = 0 if span <= 1 else (1 if span <= 5 else (2 if span <= 15 else 3))
            origin_rank = {"inline": 0, "footnote": 1, "heading_note": 2}.get(hit.get("origin", ""), 9)
            return (
                tier,
                -len(info["keys"]) if is_multi else 0,
                spec_tier,
                section_rank,
                span,
                origin_rank,
                p["ch"],
                p_num,
            )

        candidate_cap = max(limit * 3, 25)
        sorted_items = sorted(agg.items(), key=sort_key)[:candidate_cap]
        results: list[LookupResult] = []
        for pid, info in sorted_items:
            p = self.paragraphs[pid]
            hit = info["hit"]
            ch_num = p["ch"]
            ch_title = self.chapters[str(ch_num)]["title"]
            h_type = hit.get("match_type", "exact")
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
                    match_type=h_type,
                    citation=hit.get("cite", ""),
                    origin=hit.get("origin", "semantic" if h_type == "conceptual" else ""),
                    span=hit.get("span", 0),
                    matched_keys=info["keys"],
                    is_chapter_fallback=info["is_ch_fallback"],
                    score=hit.get("score"),
                )
            )

        results = self._merge_adjacent_body_results(results)[:limit]

        return {
            "query": query,
            "parsed_keys": queried_verses or queried_chapters,
            "abstained": False,
            "reason": "",
            "results": results,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Look up a scripture reference in Jesus the Christ."
    )
    parser.add_argument("query", nargs="+", help="Verse, range, chapter, or share snippet (e.g. 'John 3:16').")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument(
        "--match-type",
        choices=["all", "exact", "conceptual"],
        default="all",
        help="Filter by match type (default: all).",
    )
    parser.add_argument(
        "--semantic",
        action="store_true",
        help="Use live Gemini semantic search (Phase 3) when no supported scripture reference is detected.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    idx = JTCIndex.load(args.index)
    query_str = " ".join(args.query)
    resp = idx.search(query_str, limit=args.limit, match_type=args.match_type)

    if resp["abstained"] and args.semantic and not resp["parsed_keys"]:
        from ref_parser import is_bare_scripture_reference
        if not is_bare_scripture_reference(query_str):
            import sys
            api_dir = str(Path(__file__).resolve().parent.parent / "api")
            if api_dir not in sys.path:
                sys.path.insert(0, api_dir)
            import main as api_main
            sem = api_main.semantic_search(query_str, limit=max(args.limit * 3, 15))
            if not sem["abstained"]:
                sem_results = [
                    LookupResult(
                        pid=r["pid"],
                        chapter=r["ch"],
                        chapter_title=r["chTitle"],
                        paragraph_id=r["p"],
                        section=r["section"],
                        heading=r["heading"],
                        snippet=r["snippet"],
                        url=r["url"],
                        match_type="conceptual",
                        citation="",
                        origin="semantic",
                        span=0,
                        matched_keys=[],
                        score=r["score"],
                    )
                    for r in sem["results"]
                ]
                resp = {
                    "query": query_str,
                    "parsed_keys": ["live semantic"],
                    "abstained": False,
                    "reason": "",
                    "results": idx._merge_adjacent_body_results(sem_results)[:args.limit],
                }
            else:
                resp["reason"] = sem["reason"]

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
        p_label = r.paragraph_range or r.paragraph_id
        m_types = r.merged_match_types or [r.match_type]
        has_exact = "exact" in m_types
        has_conc = "conceptual" in m_types

        if has_exact and has_conc:
            pct = f"{round((r.conceptual_score or r.score or 0.0) * 100)}%"
            ex_badge = "Pinpoint" if r.span == 1 else f"Range ({r.span}v)"
            print(f"{rank}. Chapter {r.chapter}: {r.chapter_title} ({p_label})  [{ex_badge} + Conceptual · {pct} · Body]")
            if r.heading:
                print(f"   Section: {r.heading}")
            print(f"   Cited:   {r.citation} · plus conceptual match ({pct})")
        elif has_conc:
            pct = f"{round((r.conceptual_score or r.score or 0.0) * 100)}%"
            sec = "Notes to Chapter" if r.section == "notes" else "Body"
            print(f"{rank}. Chapter {r.chapter}: {r.chapter_title} ({p_label})  [Conceptual · {pct} · {sec}]")
            if r.heading:
                print(f"   Section: {r.heading}")
            print(f"   Match:   Conceptual similarity ({pct}) — no direct citation")
        else:
            badge = "Chapter ref" if r.is_chapter_fallback else (
                "Pinpoint" if r.span == 1 else f"Range ({r.span}v)"
            )
            sec = "Notes to Chapter" if r.section == "notes" else ORIGIN_LABELS.get(r.origin, r.origin)
            print(f"{rank}. Chapter {r.chapter}: {r.chapter_title} ({p_label})  [{badge} · {sec}]")
            if r.heading:
                print(f"   Section: {r.heading}")
            print(f"   Cited:   {r.citation}")
        print(f"   Preview: {r.snippet}")
        print(f"   Link:    {r.url}\n")


if __name__ == "__main__":
    main()
