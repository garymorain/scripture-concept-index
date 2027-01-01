"""Calibrate the Phase 3 free-text semantic search abstention threshold on golden_set.json.

Embeds all Phase 3 positive queries (m01..mN) and free-text out-of-scope negative queries
(n09, n10, n12..n16) once using gemini-embedding-001 (cached in data/raw/embed_cache/),
then reports score separation and threshold grid search.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ref_parser import parse_user_query

BUNDLE_DIR = Path("api/data")
GOLDEN_PATH = Path("eval/golden_set.json")
CACHE_PATH = Path("data/raw/embed_cache/phase3_golden_768.json")


def _load_env() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        load_dotenv(Path(".env"), override=True)
    if not os.environ.get("GEMINI_API_KEY"):
        load_dotenv(Path.home() / ".env", override=True)


def _l2_norm(vec: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec


def main() -> None:
    _load_env()
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    meta = json.loads((BUNDLE_DIR / "jtc_metadata.json").read_text(encoding="utf-8"))
    jtc_mat = np.load(BUNDLE_DIR / "jtc_embeddings.npy").astype(np.float32)
    jtc_mat = jtc_mat / np.where(
        (norms := np.linalg.norm(jtc_mat, axis=1, keepdims=True)) == 0, 1.0, norms
    )
    paras = meta["paragraphs"]

    # Collect all free-text queries (Phase 3 positives + all natural-language negatives)
    targets = [
        q
        for q in golden["queries"]
        if (q["min_phase"] == 3)
        or (q["abstain"] and not parse_user_query(q["query"]) and not any(c.isdigit() for c in q["query"]))
    ]

    cache: dict[str, list[float]] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    missing = [q["query"] for q in targets if q["query"] not in cache]
    if missing:
        client = genai.Client()
        resp = client.models.embed_content(
            model=meta["model"],
            contents=missing,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=meta["dim"],
            ),
        )
        for text, emb in zip(missing, resp.embeddings):
            cache[text] = list(emb.values)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")

    pos_q = [q for q in targets if not q["abstain"]]
    neg_q = [q for q in targets if q["abstain"]]

    print("=== Phase 3 Positive Free-Text Queries (Top-3 Raw Semantic Hits) ===")
    pos_top1: list[float] = []
    for q in pos_q:
        qv = _l2_norm(np.array(cache[q["query"]], dtype=np.float32))
        sims = jtc_mat @ qv
        top3 = np.argsort(sims)[::-1][:3]
        pos_top1.append(float(sims[top3[0]]))
        hits = ", ".join(f"Ch{paras[j]['ch']}:{paras[j]['p']}({sims[j]:.3f})" for j in top3)
        print(f"  {q['id']} exp={str(q['expected_chapters']):8s} | {hits} | {q['query'][:55]}")

    print("\n=== Phase 3 Out-of-Scope Free-Text Negatives (Top-1 Raw Semantic Score) ===")
    neg_top1: list[float] = []
    for q in neg_q:
        qv = _l2_norm(np.array(cache[q["query"]], dtype=np.float32))
        sims = jtc_mat @ qv
        j = int(np.argmax(sims))
        neg_top1.append(float(sims[j]))
        print(f"  {q['id']} top1={sims[j]:.3f} -> Ch{paras[j]['ch']}:{paras[j]['p']} | {q['query']}")

    print(f"\nPositive min top-1: {min(pos_top1):.3f} | Negative max top-1: {max(neg_top1):.3f}")

    print("\n=== Phase 3 Threshold Grid Search ===")
    for thresh in [0.60, 0.62, 0.64, 0.65, 0.66, 0.67, 0.68, 0.70]:
        hits3, mrr = 0, 0.0
        for q in pos_q:
            qv = _l2_norm(np.array(cache[q["query"]], dtype=np.float32))
            sims = jtc_mat @ qv
            above = [j for j in np.argsort(sims)[::-1][:10] if sims[j] >= thresh]
            chs = [paras[j]["ch"] for j in above]
            exp = set(q["expected_chapters"])
            if any(c in exp for c in chs[:3]):
                hits3 += 1
            for rank, c in enumerate(chs, 1):
                if c in exp:
                    mrr += 1.0 / rank
                    break
        abstain_ok = sum(1 for sc in neg_top1 if sc < thresh)
        print(
            f"  min_score={thresh:.2f} | Recall@3={hits3/len(pos_q):.1%} ({hits3}/{len(pos_q)}) "
            f"| MRR={mrr/len(pos_q):.3f} | Abstain={abstain_ok}/{len(neg_q)} ({abstain_ok/len(neg_q):.1%})"
        )


if __name__ == "__main__":
    main()
