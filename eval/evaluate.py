"""Evaluate Scripture Concept Index retrieval accuracy against eval/golden_set.json (Phases 1-4).

Tracks:
- Recall@3 (target >85-90%)
- MRR (target >0.75)
- Abstention accuracy (target >80%)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "api"))

from lookup import LibraryIndex  # noqa: E402
from ref_parser import is_bare_scripture_reference, parse_user_query  # noqa: E402

DEFAULT_GOLDEN = Path("eval/golden_set.json")
DEFAULT_INDEX = Path("data/index/library_index.json")
LEGACY_INDEX = Path("data/index/jtc_index.json")
DEFAULT_P3_CACHE = Path("data/raw/embed_cache/phase3_golden_768.json")


def _build_semantic_searcher(cache_path: Path):
    """Build a live semantic searcher using cached query embeddings (falling back to live Gemini)."""
    import main as api_main

    state = api_main.load_index_state(ROOT / "api" / "data")
    cache: dict[str, list[float]] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    def embed_with_cache(query: str, model: str, dim: int) -> np.ndarray:
        if query in cache:
            v = np.array(cache[query], dtype=np.float32)
            n = float(np.linalg.norm(v))
            return v / n if n > 0 else v
        v = api_main.embed_query(query, model, dim)
        cache[query] = v.tolist()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        return v

    def run_semantic(
        query: str,
        limit: int = 5,
        *,
        sources: list[str] | None = None,
        exclude_sources: list[str] | None = None,
    ) -> dict:
        return api_main.semantic_search(
            query,
            limit=limit,
            sources=sources,
            exclude_sources=exclude_sources,
            state=state,
            embed_fn=embed_with_cache,
        )

    return run_semantic


def evaluate(golden_path: Path, index_path: Path | None = None, max_phase: int = 4) -> None:
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    target_idx = index_path or (DEFAULT_INDEX if DEFAULT_INDEX.exists() else LEGACY_INDEX)
    idx = LibraryIndex.load(target_idx)
    p3_search = _build_semantic_searcher(DEFAULT_P3_CACHE) if max_phase >= 3 else None

    queries = [
        q for q in golden["queries"]
        if q["min_phase"] <= max_phase and (q.get("max_phase") is None or max_phase <= q["max_phase"])
    ]
    pos_queries = [q for q in queries if not q["abstain"]]
    neg_queries = [q for q in queries if q["abstain"]]

    def run_routed(q_obj: dict, limit: int = 5) -> tuple[bool, list[str], list[int], list[str]]:
        query = q_obj["query"]
        # Phase 1-3 golden queries expect JTC chapters; scope them to JTC when running on multi-source index
        sources = q_obj.get("sources")
        exclude_sources = q_obj.get("exclude_sources")
        if sources is None and exclude_sources is None and q_obj["min_phase"] <= 3 and "expected_units" not in q_obj:
            sources = ["jtc"]

        if parse_user_query(query):
            res = idx.search(query, limit=limit, sources=sources, exclude_sources=exclude_sources)
            return (
                res["abstained"],
                [f"{r.source_id}:{r.unit_id}" for r in res["results"]],
                [r.chapter for r in res["results"]],
                [r.pid for r in res["results"]],
            )
        if p3_search is not None and not is_bare_scripture_reference(query):
            res = p3_search(query, limit=limit, sources=sources, exclude_sources=exclude_sources)
            return (
                res["abstained"],
                [f"{r.get('src', 'jtc')}:{r.get('unit', r['ch'])}" for r in res["results"]],
                [r["ch"] for r in res["results"]],
                [r["pid"] for r in res["results"]],
            )
        return True, [], [], []

    recall_hits = 0
    mrr_sum = 0.0
    pos_failures: list[str] = []

    for q in pos_queries:
        _abstained, returned_units, returned_chapters, _pids = run_routed(q, limit=5)

        if "expected_units" in q:
            expected_u = set(q["expected_units"])
            if any(u in expected_u for u in returned_units[:3]):
                recall_hits += 1
            else:
                pos_failures.append(
                    f"{q['id']} ({q['query']!r}): expected units {sorted(expected_u)}, got {returned_units[:3]}"
                )
            rr = 0.0
            for rank, u in enumerate(returned_units, 1):
                if u in expected_u:
                    rr = 1.0 / rank
                    break
            mrr_sum += rr
        else:
            expected = set(q["expected_chapters"])
            if any(ch in expected for ch in returned_chapters[:3]):
                recall_hits += 1
            else:
                pos_failures.append(
                    f"{q['id']} ({q['query']!r}): expected {sorted(expected)}, got {returned_chapters[:3]}"
                )
            rr = 0.0
            for rank, ch in enumerate(returned_chapters, 1):
                if ch in expected:
                    rr = 1.0 / rank
                    break
            mrr_sum += rr

    abstain_correct = 0
    neg_failures: list[str] = []
    for q in neg_queries:
        abstained, _units, _chs, pids = run_routed(q, limit=3)
        if abstained:
            abstain_correct += 1
        else:
            neg_failures.append(
                f"{q['id']} ({q['query']!r}): expected abstain, got {pids}"
            )

    recall_at_3 = recall_hits / len(pos_queries) if pos_queries else 0.0
    mrr = mrr_sum / len(pos_queries) if pos_queries else 0.0
    abstain_acc = abstain_correct / len(neg_queries) if neg_queries else 0.0

    print(f"Golden Set Evaluation (Phase <= {max_phase}, {len(queries)} queries, index={target_idx})")
    print(f"  Positive queries:    {len(pos_queries)}")
    print(f"  Negative queries:    {len(neg_queries)}")
    print(f"  Recall@3:            {recall_at_3:.1%} ({recall_hits}/{len(pos_queries)})  [target >85%]")
    print(f"  MRR:                 {mrr:.3f}             [target >0.75]")
    print(f"  Abstention accuracy: {abstain_acc:.1%} ({abstain_correct}/{len(neg_queries)})  [target >80%]")

    if pos_failures:
        print("\nMissed Recall@3:")
        for line in pos_failures:
            print(f"  - {line}")
    if neg_failures:
        print("\nMissed Abstentions:")
        for line in neg_failures:
            print(f"  - {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Scripture Concept Index against golden set.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument("--max-phase", type=int, default=4)
    args = parser.parse_args()
    evaluate(args.golden, args.index, max_phase=args.max_phase)


if __name__ == "__main__":
    main()
