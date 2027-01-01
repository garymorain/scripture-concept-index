"""Build Phase 4 multi-source library_index.json (Schema v4.0) from registered adapters + embeddings.

Also preserves build_index() helper for Phase 1/2 unit tests.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from adapters.base import (
    DocumentParagraph,
    SourceAdapter,
    SourceConfig,
    UnitRecord,
    write_source_corpus_jsonl,
)
from adapters.registry import get_adapters, list_source_ids
from hybrid import (
    compute_exact_scores,
    compute_similarity_matrix,
    hybrid_rank_score,
    load_source_embeddings,
    load_verse_embeddings,
    select_conceptual_matches,
)
from parse_jtc import BASE_URL, ParagraphRecord
from ref_parser import format_citation_label

DEFAULT_INDEX_OUT = Path("data/index/library_index.json")
DEFAULT_EMBED_DIR = Path("data/index")

ORIGIN_RANK = {
    "inline": 0,
    "heading_scope": 1,
    "footnote": 2,
    "heading_note": 3,
    "unit_scope": 4,
}
SECTION_RANK = {
    "body": 0,
    "commentary": 0,
    "intro": 1,
    "notes": 2,
    "study_helps": 2,
}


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


def _hit_sort_key(hit: dict, para_meta: dict[str, dict], unit_orders: dict[tuple[str, str], int] | None = None) -> tuple:
    p = para_meta[hit["pid"]]
    if unit_orders is not None:
        u_ord = unit_orders.get((p["src"], p["unit"]), 0)
        src_key = p["src"]
    else:
        u_ord = p.get("ch", 0)
        src_key = ""
    return (
        _specificity_tier(hit["span"]),
        SECTION_RANK.get(p["section"], 9),
        hit["span"],
        ORIGIN_RANK.get(hit["origin"], 9),
        src_key,
        u_ord,
        _p_num(p["p"]),
    )


def build_library_index(
    source_configs: dict[str, SourceConfig],
    units_by_source: dict[str, dict[str, UnitRecord]],
    paragraphs_by_source: dict[str, list[DocumentParagraph]],
    *,
    conceptual_matches: dict[str, list[dict]] | None = None,
    exact_scores: dict[tuple[str, str], float] | None = None,
    hybrid_meta: dict | None = None,
) -> dict:
    """Build compact Schema v4.0 multi-source static hybrid index.

    Copyright enforcement:
    - Paragraphs from sources with redistributable_text=False NEVER emit a 'snippet' field.
    """
    verse_hits: dict[str, dict[str, dict]] = {}
    chapter_hits: dict[str, dict[str, dict]] = {}
    referenced_pids: set[str] = set()

    para_lookup: dict[str, DocumentParagraph] = {}
    unit_orders: dict[tuple[str, str], int] = {}
    source_order_map = {sid: idx for idx, sid in enumerate(source_configs.keys())}

    for sid, u_map in units_by_source.items():
        for uid, urec in u_map.items():
            unit_orders[(sid, uid)] = urec.order

    for sid, p_list in paragraphs_by_source.items():
        for rec in p_list:
            para_lookup[rec.pid] = rec

    def record_hit(bucket: dict[str, dict[str, dict]], key: str, rec: DocumentParagraph, hit: dict) -> None:
        referenced_pids.add(rec.pid)
        per_key = bucket.setdefault(key, {})
        existing = per_key.get(rec.pid)
        if existing is None:
            per_key[rec.pid] = hit
            return
        new_rank = (hit["span"], ORIGIN_RANK.get(hit["origin"], 9))
        old_rank = (existing["span"], ORIGIN_RANK.get(existing["origin"], 9))
        if new_rank < old_rank:
            per_key[rec.pid] = hit

    for rec in para_lookup.values():
        for occ in rec.citations:
            cit = occ.citation
            cite_label = format_citation_label(cit.book, cit.raw)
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

    conceptual_by_verse = conceptual_matches or {}
    for _v_key, c_hits in conceptual_by_verse.items():
        for h in c_hits:
            if h["pid"] in para_lookup:
                referenced_pids.add(h["pid"])

    # Build compact paragraphs table (omitting snippet for non-redistributable sources!)
    paragraphs_out: dict[str, dict] = {}
    indexed_by_source: dict[str, int] = {sid: 0 for sid in source_configs}
    for pid in sorted(
        referenced_pids,
        key=lambda x: (
            source_order_map.get(para_lookup[x].source_id, 99),
            unit_orders.get((para_lookup[x].source_id, para_lookup[x].unit_id), 0),
            _p_num(para_lookup[x].paragraph_id),
        ),
    ):
        rec = para_lookup[pid]
        cfg = source_configs[rec.source_id]
        entry: dict = {
            "src": rec.source_id,
            "unit": rec.unit_id,
            "p": rec.paragraph_id,
            "section": rec.section,
        }
        if rec.heading:
            entry["heading"] = rec.heading
        if cfg.redistributable_text and rec.snippet:
            entry["snippet"] = rec.snippet
        paragraphs_out[pid] = entry
        indexed_by_source[rec.source_id] = indexed_by_source.get(rec.source_id, 0) + 1

    # Merge exact + conceptual hits cleanly per verse key
    all_verse_keys = sorted(set(verse_hits.keys()) | set(conceptual_by_verse.keys()))
    verses_out: dict[str, list[dict]] = {}
    total_exact_links = 0
    total_conceptual_links = 0
    unique_exact_verses = 0
    unique_conceptual_only = 0
    exact_links_by_source: dict[str, int] = {sid: 0 for sid in source_configs}
    conc_links_by_source: dict[str, int] = {sid: 0 for sid in source_configs}

    for key in all_verse_keys:
        exact_dict = verse_hits.get(key, {})
        exact_list = []
        for h in exact_dict.values():
            h_copy = dict(h)
            if exact_scores and (key, h_copy["pid"]) in exact_scores:
                h_copy["score"] = exact_scores[(key, h_copy["pid"])]
            exact_list.append(h_copy)
        exact_pids = set(exact_dict.keys())

        conc_filtered = [
            h
            for h in conceptual_by_verse.get(key, [])
            if h["pid"] in paragraphs_out and h["pid"] not in exact_pids
        ]

        has_any_scores = bool(exact_scores) or bool(conc_filtered)
        if has_any_scores:
            combined = exact_list + conc_filtered

            def _sort_combined(h: dict) -> tuple:
                p = paragraphs_out[h["pid"]]
                cfg = source_configs[p["src"]]
                hs = hybrid_rank_score(h, p["section"], primary_sections=cfg.primary_sections)
                return (
                    -round(hs, 4),
                    0 if h["match_type"] == "exact" else 1,
                    source_order_map.get(p["src"], 99),
                    unit_orders.get((p["src"], p["unit"]), 0),
                    _p_num(p["p"]),
                )

            combined.sort(key=_sort_combined)
        else:
            exact_list.sort(key=lambda h: _hit_sort_key(h, paragraphs_out, unit_orders))
            combined = exact_list

        if not combined:
            continue
        verses_out[key] = combined
        total_exact_links += len(exact_list)
        total_conceptual_links += len(conc_filtered)
        for h in exact_list:
            s = paragraphs_out[h["pid"]]["src"]
            exact_links_by_source[s] = exact_links_by_source.get(s, 0) + 1
        for h in conc_filtered:
            s = paragraphs_out[h["pid"]]["src"]
            conc_links_by_source[s] = conc_links_by_source.get(s, 0) + 1
        if exact_list:
            unique_exact_verses += 1
        elif conc_filtered:
            unique_conceptual_only += 1

    chapter_refs_out: dict[str, list[dict]] = {}
    total_chapter_links = 0
    for key in sorted(chapter_hits.keys()):
        hits = sorted(
            chapter_hits[key].values(),
            key=lambda h: _hit_sort_key(h, paragraphs_out, unit_orders),
        )
        chapter_refs_out[key] = hits
        total_chapter_links += len(hits)

    by_source_stats: dict[str, dict] = {}
    for sid, cfg in source_configs.items():
        by_source_stats[sid] = {
            "units_parsed": len(units_by_source.get(sid, {})),
            "total_paragraphs_parsed": len(paragraphs_by_source.get(sid, [])),
            "paragraphs_indexed": indexed_by_source.get(sid, 0),
            "exact_verse_links": exact_links_by_source.get(sid, 0),
            "conceptual_verse_links": conc_links_by_source.get(sid, 0),
            "redistributable_text": cfg.redistributable_text,
        }

    meta: dict = {
        "schema_version": "4.0",
        "phase": 4,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stats": {
            "sources_indexed": len(source_configs),
            "total_paragraphs_parsed": sum(len(v) for v in paragraphs_by_source.values()),
            "paragraphs_indexed": len(paragraphs_out),
            "unique_verses_indexed": len(verses_out),
            "unique_verses_exact": unique_exact_verses,
            "unique_verses_conceptual_only": unique_conceptual_only,
            "unique_chapters_indexed": len(chapter_refs_out),
            "total_verse_links": total_exact_links + total_conceptual_links,
            "total_exact_verse_links": total_exact_links,
            "total_conceptual_verse_links": total_conceptual_links,
            "total_chapter_links": total_chapter_links,
            "by_source": by_source_stats,
        },
    }
    if hybrid_meta:
        meta["hybrid"] = hybrid_meta

    units_out: dict[str, dict[str, dict]] = {}
    for sid, u_map in units_by_source.items():
        units_out[sid] = {
            uid: urec.to_dict()
            for uid, urec in sorted(u_map.items(), key=lambda kv: kv[1].order)
        }

    return {
        "meta": meta,
        "sources": {sid: cfg.to_dict() for sid, cfg in source_configs.items()},
        "units": units_out,
        "paragraphs": paragraphs_out,
        "verses": verses_out,
        "chapter_refs": chapter_refs_out,
    }


def build_index(
    chapters_meta: dict[int, dict[str, str]],
    paragraphs: list[ParagraphRecord],
    *,
    conceptual_matches: dict[str, list[dict]] | None = None,
    exact_scores: dict[tuple[str, str], float] | None = None,
    hybrid_meta: dict | None = None,
) -> dict:
    """Legacy Phase 1/2 single-source JTC index builder (retained for unit-test compatibility)."""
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
        new_rank = (hit["span"], ORIGIN_RANK.get(hit["origin"], 9))
        old_rank = (existing["span"], ORIGIN_RANK.get(existing["origin"], 9))
        if new_rank < old_rank:
            per_key[rec.pid] = hit

    for rec in paragraphs:
        for occ in rec.citations:
            cit = occ.citation
            cite_label = format_citation_label(cit.book, cit.raw)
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

    conceptual_by_verse = conceptual_matches or {}
    for _v_key, c_hits in conceptual_by_verse.items():
        for h in c_hits:
            if h["pid"] in para_lookup:
                referenced_pids.add(h["pid"])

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

    all_verse_keys = sorted(set(verse_hits.keys()) | set(conceptual_by_verse.keys()))
    verses_out: dict[str, list[dict]] = {}
    total_exact_links = 0
    total_conceptual_links = 0
    unique_exact_verses = 0
    unique_conceptual_only = 0

    for key in all_verse_keys:
        exact_dict = verse_hits.get(key, {})
        exact_list = []
        for h in exact_dict.values():
            h_copy = dict(h)
            if exact_scores and (key, h_copy["pid"]) in exact_scores:
                h_copy["score"] = exact_scores[(key, h_copy["pid"])]
            exact_list.append(h_copy)
        exact_pids = set(exact_dict.keys())

        conc_filtered = [
            h
            for h in conceptual_by_verse.get(key, [])
            if h["pid"] in paragraphs_out and h["pid"] not in exact_pids
        ]

        if exact_scores:
            combined = exact_list + conc_filtered
            combined.sort(
                key=lambda h: (
                    -round(hybrid_rank_score(h, paragraphs_out[h["pid"]]["section"]), 4),
                    0 if h["match_type"] == "exact" else 1,
                    paragraphs_out[h["pid"]]["ch"],
                    _p_num(paragraphs_out[h["pid"]]["p"]),
                )
            )
        else:
            exact_list.sort(key=lambda h: _hit_sort_key(h, paragraphs_out))
            conc_filtered.sort(
                key=lambda h: (
                    -h["score"],
                    paragraphs_out[h["pid"]]["ch"],
                    _p_num(paragraphs_out[h["pid"]]["p"]),
                )
            )
            combined = exact_list + conc_filtered

        if not combined:
            continue
        verses_out[key] = combined
        total_exact_links += len(exact_list)
        total_conceptual_links += len(conc_filtered)
        if exact_list:
            unique_exact_verses += 1
        elif conc_filtered:
            unique_conceptual_only += 1

    chapter_refs_out: dict[str, list[dict]] = {}
    total_chapter_links = 0
    for key in sorted(chapter_hits.keys()):
        hits = sorted(
            chapter_hits[key].values(),
            key=lambda h: _hit_sort_key(h, paragraphs_out),
        )
        chapter_refs_out[key] = hits
        total_chapter_links += len(hits)

    is_phase2 = hybrid_meta is not None or bool(conceptual_by_verse)
    meta: dict = {
        "schema_version": "2.0" if is_phase2 else "1.0",
        "phase": 2 if is_phase2 else 1,
        "source": "Jesus the Christ (James E. Talmage, 1915, public domain)",
        "base_url": BASE_URL,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stats": {
            "chapters_parsed": len(chapters_meta),
            "total_paragraphs_parsed": len(paragraphs),
            "paragraphs_indexed": len(paragraphs_out),
            "unique_verses_indexed": len(verses_out),
            "unique_verses_exact": unique_exact_verses,
            "unique_verses_conceptual_only": unique_conceptual_only,
            "unique_chapters_indexed": len(chapter_refs_out),
            "total_verse_links": total_exact_links + total_conceptual_links,
            "total_exact_verse_links": total_exact_links,
            "total_conceptual_verse_links": total_conceptual_links,
            "total_chapter_links": total_chapter_links,
        },
    }
    if hybrid_meta:
        meta["hybrid"] = hybrid_meta

    return {
        "meta": meta,
        "chapters": {str(k): v for k, v in sorted(chapters_meta.items())},
        "paragraphs": paragraphs_out,
        "verses": verses_out,
        "chapter_refs": chapter_refs_out,
    }


def _normalize_embedded_ids(src_id: str, raw_ids: list[str]) -> list[str]:
    """Ensure embedding IDs are namespaced as '{src_id}:{unit}:{p}'."""
    prefix = f"{src_id}:"
    return [i if i.startswith(prefix) else f"{prefix}{i}" for i in raw_ids]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse registered sources and build Phase 4 multi-source data/index/library_index.json."
    )
    parser.add_argument(
        "--sources",
        type=str,
        default=",".join(list_source_ids()),
        help=f"Comma-separated source IDs (available: {', '.join(list_source_ids())}).",
    )
    parser.add_argument("--index-out", type=Path, default=DEFAULT_INDEX_OUT)
    parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBED_DIR)
    parser.add_argument("--exact-only", action="store_true", help="Skip semantic conceptual matches.")
    parser.add_argument("--min-score", type=float, default=0.685)
    parser.add_argument("--top-k-hybrid", type=int, default=3)
    parser.add_argument("--top-k-unindexed", type=int, default=5)
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()

    source_ids = [s.strip() for s in args.sources.split(",") if s.strip()]
    adapters: list[SourceAdapter] = get_adapters(source_ids)

    source_configs: dict[str, SourceConfig] = {}
    units_by_source: dict[str, dict[str, UnitRecord]] = {}
    paragraphs_by_source: dict[str, list[DocumentParagraph]] = {}

    for adapter in adapters:
        sid = adapter.config.id
        units, paras = adapter.parse_all()
        write_source_corpus_jsonl(paras, adapter.default_corpus_path)
        source_configs[sid] = adapter.config
        units_by_source[sid] = units
        paragraphs_by_source[sid] = paras

    conceptual_matches: dict[str, list[dict]] = {}
    exact_scores: dict[tuple[str, str], float] = {}
    embedded_sources: list[str] = []
    hybrid_meta: dict | None = None

    if not args.exact_only:
        verses_loaded = load_verse_embeddings(args.embeddings_dir)
        if verses_loaded is not None:
            verse_mat, verse_meta = verses_loaded
            verse_ids: list[str] = verse_meta["ids"]

            for adapter in adapters:
                sid = adapter.config.id
                src_loaded = load_source_embeddings(args.embeddings_dir, sid)
                if src_loaded is None:
                    print(f"[{sid}] No embeddings found in {args.embeddings_dir}; indexing exact citations only.")
                    continue
                src_mat, src_meta = src_loaded
                if src_meta["model"] != verse_meta["model"] or src_meta["dim"] != verse_meta["dim"]:
                    raise ValueError(f"Embedding space mismatch for source '{sid}'.")

                doc_ids = _normalize_embedded_ids(sid, src_meta["ids"])
                exact_pids_by_verse: dict[str, set[str]] = {}
                for rec in paragraphs_by_source[sid]:
                    for occ in rec.citations:
                        for v_key in occ.citation.verses:
                            exact_pids_by_verse.setdefault(v_key, set()).add(rec.pid)

                sim_matrix = compute_similarity_matrix(verse_mat, src_mat)
                src_exact_scores = compute_exact_scores(
                    sim_matrix, verse_ids, doc_ids, exact_pids_by_verse
                )
                exact_scores.update(src_exact_scores)

                src_conc = select_conceptual_matches(
                    sim_matrix,
                    verse_ids,
                    doc_ids,
                    exact_pids_by_verse,
                    min_score=args.min_score,
                    top_k_hybrid=args.top_k_hybrid,
                    top_k_unindexed=args.top_k_unindexed,
                )
                for v_key, hits in src_conc.items():
                    conceptual_matches.setdefault(v_key, []).extend(hits)
                embedded_sources.append(sid)

            if embedded_sources:
                hybrid_meta = {
                    "embedding_model": verse_meta["model"],
                    "embedding_dim": verse_meta["dim"],
                    "embedded_sources": embedded_sources,
                    "embedded_verses": len(verse_ids),
                    "min_score": args.min_score,
                    "top_k_hybrid_per_source": args.top_k_hybrid,
                    "top_k_unindexed_per_source": args.top_k_unindexed,
                    "reranking": "hybrid_score_v2",
                }

    index_data = build_library_index(
        source_configs,
        units_by_source,
        paragraphs_by_source,
        conceptual_matches=conceptual_matches or None,
        exact_scores=exact_scores or None,
        hybrid_meta=hybrid_meta,
    )

    args.index_out.parent.mkdir(parents=True, exist_ok=True)
    if args.pretty:
        json_str = json.dumps(index_data, indent=2, ensure_ascii=False)
    else:
        json_str = json.dumps(index_data, separators=(",", ":"), ensure_ascii=False)
    args.index_out.write_text(json_str, encoding="utf-8")

    stats = index_data["meta"]["stats"]
    size_kb = args.index_out.stat().st_size / 1024
    print(f"Wrote {args.index_out} (Schema v{index_data['meta']['schema_version']}, {size_kb:.1f} KB)")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
