"""Evaluate Phase 1 retrieval accuracy against eval/golden_set.json.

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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lookup import JTCIndex

DEFAULT_GOLDEN = Path("eval/golden_set.json")
DEFAULT_INDEX = Path("data/index/jtc_index.json")


def evaluate(golden_path: Path, index_path: Path, max_phase: int = 1) -> None:
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    idx = JTCIndex.load(index_path)

    queries = [q for q in golden["queries"] if q["min_phase"] <= max_phase]
    pos_queries = [q for q in queries if not q["abstain"]]
    neg_queries = [q for q in queries if q["abstain"]]

    recall_hits = 0
    mrr_sum = 0.0
    pos_failures: list[str] = []

    for q in pos_queries:
        res = idx.search(q["query"], limit=5)
        expected = set(q["expected_chapters"])
        returned_chapters = [r.chapter for r in res["results"]]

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
        res = idx.search(q["query"], limit=3)
        if res["abstained"]:
            abstain_correct += 1
        else:
            neg_failures.append(
                f"{q['id']} ({q['query']!r}): expected abstain, got {[r.pid for r in res['results']]}"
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
    parser.add_argument("--max-phase", type=int, default=1)
    args = parser.parse_args()
    evaluate(args.golden, args.index, max_phase=args.max_phase)


if __name__ == "__main__":
    main()
