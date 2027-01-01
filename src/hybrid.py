"""Phase 2 semantic similarity computation, conceptual match selection, and hybrid scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def hybrid_rank_score(hit: dict, section: str) -> float:
    """Compute a unified hybrid relevance score blending Gemini similarity and citation specificity.

    Allows high-confidence conceptual body paragraphs (e.g., an unfootnoted paragraph
    directly quoting a verse) to outrank peripheral Notes-to-Chapter mentions or broad
    multi-verse range footnotes, while keeping pinpoint body citations strongly prioritized.
    """
    sc = hit.get("score")
    if sc is None:
        return 0.0
    is_body = section == "body"
    if hit.get("match_type") == "conceptual":
        return float(sc) + (0.0 if is_body else -0.02)

    span = hit.get("span", 999)
    if span <= 1:
        bonus = 0.10 if is_body else 0.04
    elif span <= 5:
        bonus = 0.07 if is_body else 0.02
    elif span <= 15:
        bonus = 0.04 if is_body else 0.00
    else:
        bonus = 0.02 if is_body else -0.01
    return float(sc) + bonus


def load_embeddings(
    embed_dir: Path,
) -> tuple[np.ndarray, dict, np.ndarray, dict]:
    """Load L2-normalized float32 JTC and verse embedding matrices + metadata."""
    jtc_npy = embed_dir / "jtc_embeddings.npy"
    jtc_meta_path = embed_dir / "jtc_embedding_meta.json"
    verse_npy = embed_dir / "verse_embeddings.npy"
    verse_meta_path = embed_dir / "verse_embedding_meta.json"

    for p in (jtc_npy, jtc_meta_path, verse_npy, verse_meta_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing Phase 2 embedding artifact: {p}. Run src/embed_corpus.py first."
            )

    jtc_meta = json.loads(jtc_meta_path.read_text(encoding="utf-8"))
    verse_meta = json.loads(verse_meta_path.read_text(encoding="utf-8"))

    if jtc_meta["model"] != verse_meta["model"] or jtc_meta["dim"] != verse_meta["dim"]:
        raise ValueError(
            f"Incompatible embedding spaces: JTC ({jtc_meta['model']}, d={jtc_meta['dim']}) "
            f"vs verses ({verse_meta['model']}, d={verse_meta['dim']})."
        )

    jtc_mat = np.load(jtc_npy).astype(np.float32)
    verse_mat = np.load(verse_npy).astype(np.float32)

    # Re-normalize after float16 -> float32 cast for exact cosine similarity
    jtc_norms = np.linalg.norm(jtc_mat, axis=1, keepdims=True)
    jtc_mat = jtc_mat / np.where(jtc_norms == 0, 1.0, jtc_norms)
    verse_norms = np.linalg.norm(verse_mat, axis=1, keepdims=True)
    verse_mat = verse_mat / np.where(verse_norms == 0, 1.0, verse_norms)

    return jtc_mat, jtc_meta, verse_mat, verse_meta


def compute_similarity_matrix(verse_mat: np.ndarray, jtc_mat: np.ndarray) -> np.ndarray:
    """Compute cosine similarity matrix of shape (N_verses, N_jtc)."""
    return verse_mat @ jtc_mat.T


def compute_exact_scores(
    sim_matrix: np.ndarray,
    verse_ids: list[str],
    jtc_ids: list[str],
    exact_pids_by_verse: dict[str, set[str]],
) -> dict[tuple[str, str], float]:
    """Look up rounded cosine similarity scores for every (verse_key, pid) exact citation pair."""
    v_to_i = {v: i for i, v in enumerate(verse_ids)}
    p_to_j = {p: j for j, p in enumerate(jtc_ids)}
    scores: dict[tuple[str, str], float] = {}
    for v_key, pids in exact_pids_by_verse.items():
        vi = v_to_i.get(v_key)
        if vi is None:
            continue
        for pid in pids:
            pj = p_to_j.get(pid)
            if pj is not None:
                scores[(v_key, pid)] = round(float(sim_matrix[vi, pj]), 3)
    return scores


def select_conceptual_matches(
    sim_matrix: np.ndarray,
    verse_ids: list[str],
    jtc_ids: list[str],
    exact_pids_by_verse: dict[str, set[str]],
    *,
    min_score: float = 0.685,
    top_k_hybrid: int = 3,
    top_k_unindexed: int = 5,
) -> dict[str, list[dict]]:
    """Select top-K conceptual matches above min_score for each verse.

    Skips any paragraph already directly citing that verse (so conceptual hits
    always contribute distinct cross-Gospel or doctrinal commentary).
    """
    conceptual: dict[str, list[dict]] = {}
    max_k = max(top_k_hybrid, top_k_unindexed)
    if max_k <= 0:
        return conceptual

    for i, v_key in enumerate(verse_ids):
        exact_pids = exact_pids_by_verse.get(v_key, set())
        limit = top_k_hybrid if exact_pids else top_k_unindexed
        if limit <= 0:
            continue

        row = sim_matrix[i]
        above = np.flatnonzero(row >= min_score)
        if above.size == 0:
            continue

        # Sort only candidates above threshold in descending score order
        order = above[np.argsort(row[above])[::-1]]
        hits: list[dict] = []
        for j in order:
            pid = jtc_ids[int(j)]
            if pid in exact_pids:
                continue
            hits.append(
                {
                    "pid": pid,
                    "match_type": "conceptual",
                    "score": round(float(row[int(j)]), 3),
                }
            )
            if len(hits) >= limit:
                break

        if hits:
            conceptual[v_key] = hits

    return conceptual
