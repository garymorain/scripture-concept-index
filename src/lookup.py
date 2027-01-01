"""Fast multi-source lookup engine and CLI for library_index.json (Schema v4.0 + v1/v2 fallback)."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

from hybrid import DEFAULT_PRIMARY_SECTIONS, hybrid_rank_score
from ref_parser import parse_user_query

DEFAULT_INDEX_PATH = Path("data/index/library_index.json")
LEGACY_INDEX_PATH = Path("data/index/jtc_index.json")

ORIGIN_LABELS = {
    "inline": "Inline citation",
    "heading_scope": "Commentary heading",
    "footnote": "Footnote citation",
    "heading_note": "Section heading",
    "unit_scope": "Chapter overview",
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
    source_id: str = "jtc"
    source_title: str = "Jesus the Christ"
    source_abbrev: str = "JTC"
    unit_id: str = ""
    unit_label: str = ""

    def __post_init__(self) -> None:
        if self.paragraph_ids is None:
            self.paragraph_ids = [self.paragraph_id]
        if not self.paragraph_range:
            self.paragraph_range = self.paragraph_id
        if self.merged_match_types is None:
            self.merged_match_types = [self.match_type]
        if self.conceptual_score is None and self.match_type == "conceptual":
            self.conceptual_score = self.score
        if not self.unit_id:
            self.unit_id = str(self.chapter)
        if not self.unit_label:
            self.unit_label = f"Chapter {self.chapter}"


class LibraryIndex:
    """In-memory lookup wrapper supporting Schema v4.0 multi-source and legacy v1/v2 JTC indexes."""

    def __init__(self, data: dict) -> None:
        self.data = data
        self.is_v4: bool = "sources" in data and "units" in data
        self.paragraphs: dict[str, dict] = data["paragraphs"]
        self.verses: dict[str, list[dict]] = data["verses"]
        self.chapter_refs: dict[str, list[dict]] = data.get("chapter_refs", {})

        if self.is_v4:
            self.sources: dict[str, dict] = data["sources"]
            self.units: dict[str, dict[str, dict]] = data["units"]
            self.base_url: str = next(iter(self.sources.values()))["base_url"] if self.sources else ""
            self.chapters: dict[str, dict] = self.units.get("jtc", {})
        else:
            base_url = data["meta"]["base_url"]
            self.base_url = base_url
            self.chapters = data["chapters"]
            self.sources = {
                "jtc": {
                    "id": "jtc",
                    "title": "Jesus the Christ",
                    "short_title": "Jesus the Christ",
                    "abbrev": "JTC",
                    "base_url": base_url,
                    "public_domain": True,
                    "redistributable_text": True,
                    "unit_label": "Chapter",
                    "primary_sections": ["body"],
                    "sections": {"body": "Body", "notes": "Notes to Chapter"},
                }
            }
            self.units = {
                "jtc": {
                    ch_str: {
                        "slug": info["slug"],
                        "title": info["title"],
                        "label": f"Chapter {ch_str}",
                        "order": int(ch_str) if ch_str.isdigit() else 0,
                    }
                    for ch_str, info in self.chapters.items()
                }
            }

    @classmethod
    def load(cls, path: Path | None = None) -> "LibraryIndex":
        target = path
        if target is None:
            target = DEFAULT_INDEX_PATH if DEFAULT_INDEX_PATH.exists() else LEGACY_INDEX_PATH
        return cls(json.loads(target.read_text(encoding="utf-8")))

    def _para_src_unit(self, p: dict) -> tuple[str, str]:
        if self.is_v4:
            return p["src"], str(p["unit"])
        return "jtc", str(p["ch"])

    def _primary_sections(self, src_id: str) -> frozenset[str]:
        cfg = self.sources.get(src_id)
        if cfg and cfg.get("primary_sections"):
            return frozenset(cfg["primary_sections"])
        return DEFAULT_PRIMARY_SECTIONS

    def build_url(
        self,
        chapter_or_unit: int | str,
        paragraph_id: str,
        end_paragraph_id: str | None = None,
        id_spec: str | None = None,
        *,
        source_id: str = "jtc",
    ) -> str:
        src = self.sources[source_id]
        unit = self.units[source_id][str(chapter_or_unit)]
        base = src["base_url"]
        slug = unit["slug"]
        if id_spec:
            return f"{base}/{slug}?lang=eng&id={id_spec}#{paragraph_id}"
        if end_paragraph_id and end_paragraph_id != paragraph_id:
            return f"{base}/{slug}?lang=eng&id={paragraph_id}-{end_paragraph_id}#{paragraph_id}"
        return f"{base}/{slug}?lang=eng&id={paragraph_id}#{paragraph_id}"

    @staticmethod
    def _p_num(paragraph_id: str) -> int:
        return int(paragraph_id[1:]) if paragraph_id.startswith("p") and paragraph_id[1:].isdigit() else 0

    @staticmethod
    def _format_paragraph_cluster(
        p_nums: list[int],
        *,
        max_listed_segments: int = 3,
    ) -> tuple[str, str, str]:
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
        """Cluster nearby primary-section paragraphs within the same (source_id, unit_id)."""
        if len(results) <= 1:
            return results

        indexed = list(enumerate(results))
        by_group: dict[tuple[str, str], list[tuple[int, LookupResult]]] = {}
        final_ranked: list[tuple[int, LookupResult]] = []

        for orig_rank, r in indexed:
            prim = self._primary_sections(r.source_id)
            if r.section in prim and self._p_num(r.paragraph_id) > 0:
                by_group.setdefault((r.source_id, r.unit_id), []).append((orig_rank, r))
            else:
                final_ranked.append((orig_rank, r))

        for (src_id, unit_id), items in by_group.items():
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
                primary_exact = (
                    min(
                        exact_items,
                        key=lambda r: (1 if r.is_chapter_fallback else 0, r.span or 999),
                    )
                    if exact_items
                    else None
                )

                merged = LookupResult(
                    pid=best.pid,
                    chapter=best.chapter,
                    chapter_title=best.chapter_title,
                    paragraph_id=best.paragraph_id,
                    section=best.section,
                    heading=heading,
                    snippet=best.snippet,
                    url=self.build_url(unit_id, anchor_pid, id_spec=url_spec, source_id=src_id),
                    match_type=best.match_type,
                    citation="; ".join(citations) if citations else best.citation,
                    origin=primary_exact.origin if primary_exact else best.origin,
                    span=primary_exact.span if primary_exact else best.span,
                    matched_keys=merged_keys,
                    is_chapter_fallback=(
                        all(r.is_chapter_fallback for r in exact_items)
                        if exact_items and not conc_items
                        else False
                    ),
                    score=best.score,
                    paragraph_ids=p_ids,
                    paragraph_range=p_range,
                    merged_match_types=merged_types,
                    conceptual_score=best_conc_score,
                    source_id=src_id,
                    source_title=best.source_title,
                    source_abbrev=best.source_abbrev,
                    unit_id=unit_id,
                    unit_label=best.unit_label,
                )
                final_ranked.append((best_rank, merged))

        final_ranked.sort(key=lambda pair: pair[0])
        return [r for _, r in final_ranked]

    def search(
        self,
        query: str,
        limit: int = 10,
        match_type: str = "all",
        *,
        sources: list[str] | set[str] | None = None,
        exclude_sources: list[str] | set[str] | None = None,
        exclude_unit: str | None = None,
    ) -> dict:
        """Query the index using a verse, range, chapter, or Gospel Library share snippet.

        Supports optional multi-source filtering:
          - sources: allowlist of source IDs (e.g. ['jtc'] or ['ntsm'])
          - exclude_sources: denylist of source IDs (e.g. ['jtc'])
          - exclude_unit: specific '{src}:{unit}' to exclude (e.g. 'jtc:17')
        """
        citations = parse_user_query(query)
        if not citations:
            return {
                "query": query,
                "parsed_keys": [],
                "abstained": True,
                "reason": "No supported scripture reference (New Testament, 3 Nephi 11–30, or Joseph Smith—Matthew) detected in query.",
                "results": [],
            }

        allow_src = {s.strip().lower() for s in sources} if sources else None
        deny_src = {s.strip().lower() for s in exclude_sources} if exclude_sources else set()
        deny_unit = exclude_unit.strip() if exclude_unit else ""

        queried_verses: list[str] = []
        queried_chapters: list[str] = []
        for cit in citations:
            queried_verses.extend(cit.verses)
            queried_chapters.extend(cit.chapters)
        queried_verses = list(dict.fromkeys(queried_verses))
        queried_chapters = list(dict.fromkeys(queried_chapters))

        agg: dict[str, dict] = {}
        source_order = {sid: i for i, sid in enumerate(self.sources.keys())}

        def _hit_tier(hit: dict, is_ch_fallback: bool) -> int:
            if is_ch_fallback:
                return 2
            return 1 if hit.get("match_type") == "conceptual" else 0

        def add_hit(pid: str, hit: dict, key: str, is_ch_fallback: bool) -> None:
            p = self.paragraphs.get(pid)
            if p is None:
                return
            src_id, unit_id = self._para_src_unit(p)
            if allow_src is not None and src_id not in allow_src:
                return
            if src_id in deny_src:
                return
            if deny_unit and f"{src_id}:{unit_id}" == deny_unit:
                return

            h_type = hit.get("match_type", "exact")
            if match_type != "all" and h_type != match_type:
                return

            tier = _hit_tier(hit, is_ch_fallback)
            score = hit.get("score")
            prim = self._primary_sections(src_id)
            has_hybrid_signal = (not is_ch_fallback) and (
                score is not None or (self.is_v4 and h_type == "exact")
            )
            h_score = (
                hybrid_rank_score(hit, p["section"], primary_sections=prim)
                if has_hybrid_signal
                else None
            )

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
                "reason": "No direct citations or high-confidence conceptual matches found in the selected sources for this reference.",
                "results": [],
            }

        is_multi = len(queried_verses) > 1 or bool(queried_chapters)
        use_hybrid_rerank = any(
            not info["is_ch_fallback"] and info["max_hybrid"] is not None and info["tier"] == 0
            for info in agg.values()
        )

        def sort_key(item: tuple[str, dict]) -> tuple:
            pid, info = item
            hit = info["hit"]
            p = self.paragraphs[pid]
            src_id, unit_id = self._para_src_unit(p)
            unit_info = self.units[src_id][unit_id]
            u_ord = unit_info.get("order", 0)
            prim = self._primary_sections(src_id)
            tier = info["tier"]
            section_rank = 0 if p["section"] in prim else 1
            p_num = self._p_num(p["p"])
            s_ord = source_order.get(src_id, 99)

            if use_hybrid_rerank and not info["is_ch_fallback"] and info["max_hybrid"] is not None:
                multi_bonus = 0.025 * math.log1p(len(info["keys"]) - 1) if is_multi else 0.0
                return (
                    0,
                    -round(info["max_hybrid"] + multi_bonus, 4),
                    0 if hit.get("match_type") != "conceptual" else 1,
                    -len(info["keys"]) if is_multi else 0,
                    section_rank,
                    s_ord,
                    u_ord,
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
                    s_ord,
                    0,
                    u_ord,
                    p_num,
                )

            span = hit.get("span", 999)
            spec_tier = 0 if span <= 1 else (1 if span <= 5 else (2 if span <= 15 else 3))
            origin_rank = {
                "inline": 0,
                "heading_scope": 1,
                "footnote": 2,
                "heading_note": 3,
                "unit_scope": 4,
            }.get(hit.get("origin", ""), 9)
            return (
                tier,
                -len(info["keys"]) if is_multi else 0,
                spec_tier,
                section_rank,
                span,
                origin_rank,
                s_ord,
                u_ord,
                p_num,
            )

        candidate_cap = max(limit * 3, 25)
        sorted_items = sorted(agg.items(), key=sort_key)[:candidate_cap]
        results: list[LookupResult] = []
        for pid, info in sorted_items:
            p = self.paragraphs[pid]
            src_id, unit_id = self._para_src_unit(p)
            src_info = self.sources[src_id]
            unit_info = self.units[src_id][unit_id]
            hit = info["hit"]
            ch_num = int(unit_id) if unit_id.isdigit() else unit_info.get("order", 0)
            h_type = hit.get("match_type", "exact")
            results.append(
                LookupResult(
                    pid=pid,
                    chapter=ch_num,
                    chapter_title=unit_info["title"],
                    paragraph_id=p["p"],
                    section=p["section"],
                    heading=p.get("heading", ""),
                    snippet=p.get("snippet", ""),
                    url=self.build_url(unit_id, p["p"], source_id=src_id),
                    match_type=h_type,
                    citation=hit.get("cite", ""),
                    origin=hit.get("origin", "semantic" if h_type == "conceptual" else ""),
                    span=hit.get("span", 0),
                    matched_keys=info["keys"],
                    is_chapter_fallback=info["is_ch_fallback"],
                    score=hit.get("score"),
                    source_id=src_id,
                    source_title=src_info["short_title"],
                    source_abbrev=src_info["abbrev"],
                    unit_id=unit_id,
                    unit_label=unit_info.get("label", f"Chapter {ch_num}"),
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


# Backwards-compatible alias for Phase 1–3 code and tests
JTCIndex = LibraryIndex


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Look up a scripture reference or concept across indexed Gospel Library sources."
    )
    parser.add_argument("query", nargs="+", help="Verse, range, chapter, question, or share snippet.")
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument(
        "--match-type",
        choices=["all", "exact", "conceptual"],
        default="all",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="",
        help="Comma-separated source IDs to include (e.g. 'jtc' or 'ntsm').",
    )
    parser.add_argument(
        "--exclude-source",
        type=str,
        default="",
        help="Comma-separated source IDs to exclude (e.g. 'jtc').",
    )
    parser.add_argument(
        "--semantic",
        action="store_true",
        help="Use live Gemini semantic search when no supported scripture reference is detected.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    idx = LibraryIndex.load(args.index)
    query_str = " ".join(args.query)
    allow_sources = [s.strip() for s in args.source.split(",") if s.strip()] or None
    deny_sources = [s.strip() for s in args.exclude_source.split(",") if s.strip()] or None

    resp = idx.search(
        query_str,
        limit=args.limit,
        match_type=args.match_type,
        sources=allow_sources,
        exclude_sources=deny_sources,
    )

    if resp["abstained"] and args.semantic and not resp["parsed_keys"]:
        from ref_parser import is_bare_scripture_reference

        if not is_bare_scripture_reference(query_str):
            import sys

            api_dir = str(Path(__file__).resolve().parent.parent / "api")
            if api_dir not in sys.path:
                sys.path.insert(0, api_dir)
            import main as api_main

            sem = api_main.semantic_search(
                query_str,
                limit=max(args.limit * 3, 15),
                sources=allow_sources,
                exclude_sources=deny_sources,
            )
            if not sem["abstained"]:
                sem_results = [
                    LookupResult(
                        pid=r["pid"],
                        chapter=r["ch"],
                        chapter_title=r["chTitle"],
                        paragraph_id=r["p"],
                        section=r["section"],
                        heading=r["heading"],
                        snippet=r.get("snippet", ""),
                        url=r["url"],
                        match_type="conceptual",
                        citation="",
                        origin="semantic",
                        span=0,
                        matched_keys=[],
                        score=r["score"],
                        source_id=r.get("src", "jtc"),
                        source_title=r.get("sourceTitle", "Jesus the Christ"),
                        source_abbrev=r.get("sourceAbbrev", "JTC"),
                        unit_id=str(r.get("unit", r["ch"])),
                        unit_label=r.get("unitLabel", f"Chapter {r['ch']}"),
                    )
                    for r in sem["results"]
                ]
                resp = {
                    "query": query_str,
                    "parsed_keys": ["live semantic"],
                    "abstained": False,
                    "reason": "",
                    "results": idx._merge_adjacent_body_results(sem_results)[: args.limit],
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
    print(f"Top {len(resp['results'])} match(es):\n")

    for rank, r in enumerate(resp["results"], 1):
        p_label = r.paragraph_range or r.paragraph_id
        m_types = r.merged_match_types or [r.match_type]
        has_exact = "exact" in m_types
        has_conc = "conceptual" in m_types
        src_tag = f"[{r.source_abbrev}]"

        if has_exact and has_conc:
            pct = f"{round((r.conceptual_score or r.score or 0.0) * 100)}%"
            ex_badge = "Pinpoint" if r.span == 1 else f"Range ({r.span}v)"
            print(f"{rank}. {src_tag} {r.unit_label}: {r.chapter_title} ({p_label})  [{ex_badge} + Conceptual · {pct}]")
            if r.heading:
                print(f"   Section: {r.heading}")
            print(f"   Cited:   {r.citation} · plus conceptual match ({pct})")
        elif has_conc:
            pct = f"{round((r.conceptual_score or r.score or 0.0) * 100)}%"
            print(f"{rank}. {src_tag} {r.unit_label}: {r.chapter_title} ({p_label})  [Conceptual · {pct}]")
            if r.heading:
                print(f"   Section: {r.heading}")
            print(f"   Match:   Conceptual similarity ({pct}) — no direct citation")
        else:
            badge = "Chapter ref" if r.is_chapter_fallback else (
                "Pinpoint" if r.span == 1 else f"Range ({r.span}v)"
            )
            sec = ORIGIN_LABELS.get(r.origin, r.origin)
            print(f"{rank}. {src_tag} {r.unit_label}: {r.chapter_title} ({p_label})  [{badge} · {sec}]")
            if r.heading:
                print(f"   Section: {r.heading}")
            print(f"   Cited:   {r.citation}")
        if r.snippet:
            print(f"   Preview: {r.snippet}")
        print(f"   Link:    {r.url}\n")


if __name__ == "__main__":
    main()
