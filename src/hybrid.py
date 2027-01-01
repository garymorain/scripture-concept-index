"""Phase 2/4 semantic similarity computation, conceptual match selection, and hybrid scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_PRIMARY_SECTIONS: frozenset[str] = frozenset({"body", "commentary", "intro"})
UNSCORED_EXACT_BASE = 0.72


def hybrid_rank_score(
    hit: dict,
    section: str,
    *,
    primary_sections: frozenset[str] | set[str] | tuple[str, ...] | None = None,
) -> float:
    """Compute a unified hybrid relevance score blending Gemini similarity and citation specificity.

    Allows high-confidence conceptual body/commentary paragraphs (e.g., an unfootnoted paragraph
    directly quoting a verse) to outrank peripheral Notes-to-Chapter / Study Helps mentions or broad
    multi-verse range footnotes, while keeping pinpoint body/commentary citations strongly prioritized.
    """
    prim = DEFAULT_PRIMARY_SECTIONS if primary_sections is None else primary_sections
    is_primary = section in prim
    sc = hit.get("score")

    if hit.get("match_type") == "conceptual":
        if sc is None:
            return 0.0
        return float(sc) + (0.0 if is_primary else -0.02)

    base = float(sc) if sc is not None else UNSCORED_EXACT_BASE
    span = hit.get("span", 999)
    if span <= 1:
        bonus = 0.10 if is_primary else 0.04
    elif span <= 5:
        bonus = 0.07 if is_primary else 0.02
    elif span <= 15:
        bonus = 0.04 if is_primary else 0.00
    else:
        bonus = 0.02 if is_primary else -0.01
    return base + bonus


def _load_normalized_matrix(npy_path: Path) -> np.ndarray:
    mat = np.load(npy_path).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(norms == 0, 1.0, norms)


def load_source_embeddings(
    embed_dir: Path,
    source_id: str,
) -> tuple[np.ndarray, dict] | None:
    """Load L2-normalized float32 embeddings + metadata for one source, or None if unavailable."""
    npy_path = embed_dir / f"{source_id}_embeddings.npy"
    meta_path = embed_dir / f"{source_id}_embedding_meta.json"
    if not npy_path.exists() or not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mat = _load_normalized_matrix(npy_path)
    return mat, meta


def load_verse_embeddings(embed_dir: Path) -> tuple[np.ndarray, dict] | None:
    """Load L2-normalized float32 verse embeddings + metadata, or None if unavailable."""
    npy_path = embed_dir / "verse_embeddings.npy"
    meta_path = embed_dir / "verse_embedding_meta.json"
    if not npy_path.exists() or not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mat = _load_normalized_matrix(npy_path)
    return mat, meta


def load_embeddings(
    embed_dir: Path,
) -> tuple[np.ndarray, dict, np.ndarray, dict]:
    """Load L2-normalized float32 JTC and verse embedding matrices + metadata (Phase 2 helper)."""
    jtc = load_source_embeddings(embed_dir, "jtc")
    verses = load_verse_embeddings(embed_dir)
    if jtc is None:
        raise FileNotFoundError(
            f"Missing JTC embedding artifact in {embed_dir}. Run src/embed_corpus.py first."
        )
    if verses is None:
        raise FileNotFoundError(
            f"Missing verse embedding artifact in {embed_dir}. Run src/embed_corpus.py first."
        )
    jtc_mat, jtc_meta = jtc
    verse_mat, verse_meta = verses

    if jtc_meta["model"] != verse_meta["model"] or jtc_meta["dim"] != verse_meta["dim"]:
        raise ValueError(
            f"Incompatible embedding spaces: JTC ({jtc_meta['model']}, d={jtc_meta['dim']}) "
            f"vs verses ({verse_meta['model']}, d={verse_meta['dim']})."
        )
    return jtc_mat, jtc_meta, verse_mat, verse_meta


def compute_similarity_matrix(verse_mat: np.ndarray, doc_mat: np.ndarray) -> np.ndarray:
    """Compute cosine similarity matrix of shape (N_verses, N_docs)."""
    return verse_mat @ doc_mat.T


def compute_exact_scores(
    sim_matrix: np.ndarray,
    verse_ids: list[str],
    doc_ids: list[str],
    exact_pids_by_verse: dict[str, set[str]],
) -> dict[tuple[str, str], float]:
    """Look up rounded cosine similarity scores for every (verse_key, pid) exact citation pair."""
    v_to_i = {v: i for i, v in enumerate(verse_ids)}
    p_to_j = {p: j for j, p in enumerate(doc_ids)}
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
    doc_ids: list[str],
    exact_pids_by_verse: dict[str, set[str]],
    *,
    min_score: float = 0.685,
    top_k_hybrid: int = 3,
    top_k_unindexed: int = 5,
) -> dict[str, list[dict]]:
    """Select top-K conceptual matches above min_score for each verse within one source.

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

        order = above[np.argsort(row[above])[::-1]]
        hits: list[dict] = []
        for j in order:
            pid = doc_ids[int(j)]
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
