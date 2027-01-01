"""Calibrate the Phase 2 cosine similarity threshold (min_score) on real Gemini embeddings.

Reports:
1. Similarity score distributions:
   - Known exact citation pairs (ground-truth positives)
   - Random verse-paragraph pairs (background noise floor)
   - Top-1 conceptual score per unindexed verse
2. Detailed inspection of Phase 2 golden set queries (p01..pN)
3. Grid search over min_score showing Recall@3, MRR, abstention accuracy, and verse coverage
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from build_index import build_index
from hybrid import (
    compute_exact_scores,
    compute_similarity_matrix,
    load_embeddings,
    select_conceptual_matches,
)
from lookup import JTCIndex
from parse_jtc import parse_all_chapters


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Phase 2 conceptual similarity threshold.")
    parser.add_argument("--html-dir", type=Path, default=Path("data/raw/jtc_html"))
    parser.add_argument("--embeddings-dir", type=Path, default=Path("data/index"))
    parser.add_argument("--golden", type=Path, default=Path("eval/golden_set.json"))
    parser.add_argument("--top-k-hybrid", type=int, default=3)
    parser.add_argument("--top-k-unindexed", type=int, default=5)
    args = parser.parse_args()

    chapters_meta, paragraphs = parse_all_chapters(args.html_dir)
    jtc_mat, jtc_meta, verse_mat, verse_meta = load_embeddings(args.embeddings_dir)
    sim = compute_similarity_matrix(verse_mat, jtc_mat)

    verse_ids: list[str] = verse_meta["ids"]
    jtc_ids: list[str] = jtc_meta["ids"]
    v_to_i = {v: i for i, v in enumerate(verse_ids)}
    p_to_j = {p: j for j, p in enumerate(jtc_ids)}
    pid_to_rec = {p.pid: p for p in paragraphs}

    exact_pids_by_verse: dict[str, set[str]] = {}
    for rec in paragraphs:
        for occ in rec.citations:
            for v_key in occ.citation.verses:
                exact_pids_by_verse.setdefault(v_key, set()).add(rec.pid)

    # 1. Distribution stats
    exact_scores: list[float] = []
    for v_key, pids in exact_pids_by_verse.items():
        if v_key not in v_to_i:
            continue
        vi = v_to_i[v_key]
        for pid in pids:
            if pid in p_to_j:
                exact_scores.append(float(sim[vi, p_to_j[pid]]))

    rng = np.random.default_rng(42)
    rand_v = rng.integers(0, len(verse_ids), size=20000)
    rand_p = rng.integers(0, len(jtc_ids), size=20000)
    rand_scores = sim[rand_v, rand_p]

    unindexed_top1: list[float] = []
    for i, v_key in enumerate(verse_ids):
        if v_key not in exact_pids_by_verse:
            unindexed_top1.append(float(np.max(sim[i])))

    def pct_str(arr: np.ndarray | list[float]) -> str:
        a = np.asarray(arr)
        ps = np.percentile(a, [5, 25, 50, 75, 95, 99])
        return (
            f"mean={a.mean():.3f} | p5={ps[0]:.3f} p25={ps[1]:.3f} "
            f"p50={ps[2]:.3f} p75={ps[3]:.3f} p95={ps[4]:.3f} p99={ps[5]:.3f}"
        )

    print("=== Similarity Score Distributions (gemini-embedding-001) ===")
    print(f"Known exact citation pairs ({len(exact_scores):5d}): {pct_str(exact_scores)}")
    print(f"Random background pairs    (20000): {pct_str(rand_scores)}")
    print(f"Unindexed verse top-1      ({len(unindexed_top1):5d}): {pct_str(unindexed_top1)}")

    # 2. Inspect Phase 2 golden queries
    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    p2_queries = [q for q in golden["queries"] if q["min_phase"] == 2]
    print("\n=== Phase 2 Golden Queries (Top-5 raw semantic hits) ===")
    for q in p2_queries:
        v_key = q["query"]
        # Normalize common query strings via ref_parser
        from ref_parser import parse_user_query
        cits = parse_user_query(v_key)
        keys = [k for c in cits for k in c.verses]
        if not keys or keys[0] not in v_to_i:
            print(f"  {q['id']} ({v_key}): unable to map to single verse")
            continue
        vi = v_to_i[keys[0]]
        top_j = np.argsort(sim[vi])[::-1][:5]
        hits_str = ", ".join(
            f"Ch{pid_to_rec[jtc_ids[j]].chapter}:{pid_to_rec[jtc_ids[j]].paragraph_id}({sim[vi, j]:.3f})"
            for j in top_j
        )
        print(f"  {q['id']} {keys[0]:12s} exp={q['expected_chapters']} -> {hits_str}")

    # 3. Sample genealogy verses (likely low relevance)
    print("\n=== Sample Genealogy Verses (Matt 1:3-12) Top-1 Scores ===")
    for v in range(3, 13):
        vk = f"Matt 1:{v}"
        vi = v_to_i[vk]
        j = int(np.argmax(sim[vi]))
        rec = pid_to_rec[jtc_ids[j]]
        print(f"  {vk:10s} -> Ch{rec.chapter}:{rec.paragraph_id} ({sim[vi, j]:.3f}) | {rec.chapter_title}")

    # 4. Grid search over min_score
    print("\n=== Threshold Grid Search (Phase <= 2 Golden Set) ===")
    pos_queries = [q for q in golden["queries"] if q["min_phase"] <= 2 and not q["abstain"]]
    neg_queries = [q for q in golden["queries"] if q["min_phase"] <= 2 and q["abstain"]]

    exact_scores = compute_exact_scores(sim, verse_ids, jtc_ids, exact_pids_by_verse)

    for thresh in [0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72, 0.75]:
        conc = select_conceptual_matches(
            sim,
            verse_ids,
            jtc_ids,
            exact_pids_by_verse,
            min_score=thresh,
            top_k_hybrid=args.top_k_hybrid,
            top_k_unindexed=args.top_k_unindexed,
        )
        data = build_index(
            chapters_meta,
            paragraphs,
            conceptual_matches=conc,
            exact_scores=exact_scores,
        )
        idx = JTCIndex(data)

        hits_at_3 = 0
        mrr_sum = 0.0
        for q in pos_queries:
            res = idx.search(q["query"], limit=5)
            expected = set(q["expected_chapters"])
            chs = [r.chapter for r in res["results"]]
            if any(c in expected for c in chs[:3]):
                hits_at_3 += 1
            for rank, c in enumerate(chs, 1):
                if c in expected:
                    mrr_sum += 1.0 / rank
                    break

        abstain_ok = sum(1 for q in neg_queries if idx.search(q["query"], limit=3)["abstained"])
        st = data["meta"]["stats"]
        cov_pct = 100.0 * st["unique_verses_indexed"] / len(verse_ids)
        print(
            f"  min_score={thresh:.2f} | Recall@3={hits_at_3/len(pos_queries):.1%} ({hits_at_3}/{len(pos_queries)}) "
            f"| MRR={mrr_sum/len(pos_queries):.3f} | Abstain={abstain_ok}/{len(neg_queries)} "
            f"| Verses={st['unique_verses_indexed']}/{len(verse_ids)} ({cov_pct:.1f}%) "
            f"| ConcLinks={st['total_conceptual_verse_links']} | Paras={st['paragraphs_indexed']}"
        )


if __name__ == "__main__":
    main()
