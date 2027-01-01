"""Evaluate Scripture Concept Index retrieval accuracy against eval/golden_set.json (Phases 1-3).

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

from lookup import JTCIndex  # noqa: E402
from ref_parser import is_bare_scripture_reference, parse_user_query  # noqa: E402

DEFAULT_GOLDEN = Path("eval/golden_set.json")
DEFAULT_INDEX = Path("data/index/jtc_index.json")
DEFAULT_P3_CACHE = Path("data/raw/embed_cache/phase3_golden_768.json")


def _build_phase3_searcher(cache_path: Path):
    """Build a Phase 3 semantic searcher using cached query embeddings (falling back to live Gemini)."""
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

    def run_semantic(query: str, limit: int = 5) -> dict:
        return api_main.semantic_search(
            query,
            limit=limit,
            state=state,
            embed_fn=embed_with_cache,
        )

    return run_semantic


def evaluate(golden_path: Path, index_path: Path, max_phase: int = 1) -> None:
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    idx = JTCIndex.load(index_path)
    p3_search = _build_phase3_searcher(DEFAULT_P3_CACHE) if max_phase >= 3 else None

    queries = [q for q in golden["queries"] if q["min_phase"] <= max_phase]
    pos_queries = [q for q in queries if not q["abstain"]]
    neg_queries = [q for q in queries if q["abstain"]]

    def run_routed(query: str, limit: int = 5) -> tuple[bool, list[int], list[str]]:
        # Local-first routing (exact mirror of PWA Phase 3 routing)
        if parse_user_query(query):
            res = idx.search(query, limit=limit)
            return res["abstained"], [r.chapter for r in res["results"]], [r.pid for r in res["results"]]
        if p3_search is not None and not is_bare_scripture_reference(query):
            res = p3_search(query, limit=limit)
            return res["abstained"], [r["ch"] for r in res["results"]], [r["pid"] for r in res["results"]]
        return True, [], []

    recall_hits = 0
    mrr_sum = 0.0
    pos_failures: list[str] = []

    for q in pos_queries:
        _abstained, returned_chapters, _pids = run_routed(q["query"], limit=5)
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
        abstained, _chs, pids = run_routed(q["query"], limit=3)
        if abstained:
            abstain_correct += 1
        else:
            neg_failures.append(
                f"{q['id']} ({q['query']!r}): expected abstain, got {pids}"
            )

    recall_at_3 = recall_hits / len(pos_queries) if pos_queries else 0.0
    mrr = mrr_sum / len(pos_queries) if pos_queries else 0.0
    abstain_acc = abstain_correct / len(neg_queries) if neg_queries else 0.0

    print(f"Golden Set Evaluation (Phase <= {max_phase}, {len(queries)} queries)")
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
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--max-phase", type=int, default=2)
    args = parser.parse_args()
    evaluate(args.golden, args.index, max_phase=args.max_phase)


if __name__ == "__main__":
    main()
