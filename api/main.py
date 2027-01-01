"""Phase 3/4 Google Cloud Run Function — unified live semantic search across Gospel Library sources.

Supports:
- Schema v4.0 unified serving bundle (api/data/library_embeddings.npy + library_metadata.json)
- Legacy Phase 3 JTC bundle fallback (api/data/jtc_embeddings.npy + jtc_metadata.json)
- Optional source filtering: `sources` allowlist, `exclude_sources` denylist, `exclude_unit`
- Copyright guardrail: non-redistributable sources emit empty `snippet` ("")

Entry point: `search` (HTTP Cloud Run Function via functions-framework).
Run locally:
    .venv/bin/functions-framework --source api/main.py --target search --port 8080
"""

from __future__ import annotations

import hmac
import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Callable

import functions_framework
import numpy as np
from dotenv import load_dotenv
from flask import Request, jsonify
from google import genai
from google.genai import types

DEFAULT_MIN_SCORE = 0.62
DEFAULT_LIMIT = 10
MAX_LIMIT = 25
MIN_QUERY_CHARS = 3
MAX_QUERY_CHARS = 1000
DEFAULT_RATE_LIMIT_PER_MIN = 30
DEFAULT_PRIMARY_SECTIONS = frozenset({"body", "commentary", "intro"})

DEFAULT_ALLOWED_ORIGINS = {
    "https://jtc.garymorain.com",
    "https://garymorain.github.io",
    "http://127.0.0.1:8421",
    "http://localhost:8421",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
}

_DATA_DIR = Path(__file__).resolve().parent / "data"
_STATE: dict | None = None
_CLIENT: genai.Client | None = None
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def _load_env() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        load_dotenv(Path(".env"), override=True)
    if not os.environ.get("GEMINI_API_KEY"):
        load_dotenv(Path.home() / ".env", override=True)


def _get_allowed_origins() -> set[str]:
    raw = os.environ.get("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return DEFAULT_ALLOWED_ORIGINS
    return {o.strip().rstrip("/") for o in raw.split(",") if o.strip()}


def _cors_headers(origin: str | None) -> dict[str, str]:
    allowed = _get_allowed_origins()
    headers = {
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, X-Study-Token",
        "Access-Control-Max-Age": "3600",
        "Vary": "Origin",
    }
    if origin:
        cleaned = origin.rstrip("/")
        if "*" in allowed:
            headers["Access-Control-Allow-Origin"] = "*"
        elif cleaned in allowed:
            headers["Access-Control-Allow-Origin"] = cleaned
    return headers


def _check_rate_limit(client_ip: str) -> bool:
    limit = int(os.environ.get("RATE_LIMIT_PER_MIN", DEFAULT_RATE_LIMIT_PER_MIN))
    if limit <= 0:
        return True
    now = time.monotonic()
    window = _RATE_BUCKETS[client_ip]
    while window and now - window[0] > 60.0:
        window.popleft()
    if len(window) >= limit:
        return False
    window.append(now)
    return True


def _normalize_state(meta: dict, mat: np.ndarray) -> dict:
    """Build normalized in-memory index state supporting both Schema v4.0 and legacy v3.0."""
    is_v4 = "sources" in meta and "units" in meta
    paras: list[dict] = meta["paragraphs"]
    n_rows = len(paras)

    if is_v4:
        sources = meta["sources"]
        units = meta["units"]
        row_sources = [p["src"] for p in paras]
        row_units = [f"{p['src']}:{p['unit']}" for p in paras]
    else:
        base_url = meta["base_url"]
        sources = {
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
        units = {
            "jtc": {
                ch_str: {
                    "slug": info["slug"],
                    "title": info["title"],
                    "label": f"Chapter {ch_str}",
                    "order": int(ch_str) if ch_str.isdigit() else 0,
                }
                for ch_str, info in meta["chapters"].items()
            }
        }
        row_sources = ["jtc"] * n_rows
        row_units = [f"jtc:{p['ch']}" for p in paras]

    source_masks: dict[str, np.ndarray] = {}
    for sid in sources:
        source_masks[sid] = np.array([s == sid for s in row_sources], dtype=bool)

    return {
        "meta": meta,
        "mat": mat,
        "is_v4": is_v4,
        "sources": sources,
        "units": units,
        "source_masks": source_masks,
        "row_sources": row_sources,
        "row_units": row_units,
    }


def load_index_state(data_dir: Path | None = None) -> dict:
    """Load normalized float32 unified embedding matrix + metadata once per container lifetime."""
    global _STATE
    if _STATE is not None and data_dir is None:
        return _STATE

    base = data_dir or Path(os.environ.get("JTC_DATA_DIR", str(_DATA_DIR)))
    v4_npy = base / "library_embeddings.npy"
    v4_meta = base / "library_metadata.json"
    v3_npy = base / "jtc_embeddings.npy"
    v3_meta = base / "jtc_metadata.json"

    if v4_npy.exists() and v4_meta.exists():
        npy_path, meta_path = v4_npy, v4_meta
    elif v3_npy.exists() and v3_meta.exists():
        npy_path, meta_path = v3_npy, v3_meta
    else:
        raise FileNotFoundError(
            f"Missing serving bundle in {base}. Run `.venv/bin/python src/export_serving_bundle.py` first."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mat = np.load(npy_path).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.where(norms == 0, 1.0, norms)

    state = _normalize_state(meta, mat)
    if data_dir is None:
        _STATE = state
    return state


def embed_query(query: str, model: str, dim: int) -> np.ndarray:
    """Embed a single free-text query with gemini-embedding-001 (RETRIEVAL_QUERY) and L2-normalize."""
    global _CLIENT
    _load_env()
    if _CLIENT is None:
        _CLIENT = genai.Client()

    resp = _CLIENT.models.embed_content(
        model=model,
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=dim,
        ),
    )
    vec = np.array(resp.embeddings[0].values, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def _clean_source_list(raw: list[str] | tuple[str, ...] | set[str] | None) -> list[str]:
    if not raw:
        return []
    return [str(s).strip().lower() for s in raw if str(s).strip()]


def semantic_search(
    query: str,
    *,
    limit: int = DEFAULT_LIMIT,
    min_score: float | None = None,
    sources: list[str] | None = None,
    exclude_sources: list[str] | None = None,
    exclude_unit: str | None = None,
    state: dict | None = None,
    embed_fn: Callable[[str, str, int], np.ndarray] | None = None,
) -> dict:
    """Execute live cosine-similarity search across the unified Gospel Library vector matrix."""
    raw_st = state or load_index_state()
    st = raw_st if "source_masks" in raw_st else _normalize_state(raw_st["meta"], raw_st["mat"])

    meta = st["meta"]
    mat: np.ndarray = st["mat"]
    available_sources: dict[str, dict] = st["sources"]
    units_by_src: dict[str, dict[str, dict]] = st["units"]
    source_masks: dict[str, np.ndarray] = st["source_masks"]
    row_units: list[str] = st["row_units"]

    threshold = (
        min_score
        if min_score is not None
        else float(os.environ.get("MIN_SCORE", DEFAULT_MIN_SCORE))
    )

    allow_list = _clean_source_list(sources)
    deny_list = _clean_source_list(exclude_sources)
    deny_unit = (exclude_unit or "").strip()

    # Validate explicitly requested allowlist source IDs
    unknown = [s for s in allow_list if s not in available_sources]
    if unknown:
        raise ValueError(
            f"Unknown source(s): {', '.join(unknown)}. Available: {', '.join(available_sources.keys())}"
        )

    n_rows = mat.shape[0]
    if allow_list:
        mask = np.zeros(n_rows, dtype=bool)
        for sid in allow_list:
            mask |= source_masks[sid]
    else:
        mask = np.ones(n_rows, dtype=bool)

    for sid in deny_list:
        if sid in source_masks:
            mask &= ~source_masks[sid]

    if deny_unit:
        unit_mask = np.array([u != deny_unit for u in row_units], dtype=bool)
        mask &= unit_mask

    if not np.any(mask):
        return {
            "query": query,
            "mode": "semantic",
            "model": meta["model"],
            "min_score": threshold,
            "abstained": True,
            "reason": "No indexed sources match the current source filter.",
            "results": [],
        }

    embedder = embed_fn or embed_query
    q_vec = embedder(query, meta["model"], int(meta["dim"]))
    sims = mat @ q_vec
    masked_sims = np.where(mask, sims, -1.0)

    above = np.flatnonzero(masked_sims >= threshold)
    if above.size == 0:
        return {
            "query": query,
            "mode": "semantic",
            "model": meta["model"],
            "min_score": threshold,
            "abstained": True,
            "reason": "No high-confidence conceptual match found in the selected sources for that query.",
            "results": [],
        }

    paras = meta["paragraphs"]
    is_v4 = st["is_v4"]

    def _rank_key(j: int) -> float:
        p = paras[j]
        sid = p["src"] if is_v4 else "jtc"
        prim = set(available_sources[sid].get("primary_sections") or DEFAULT_PRIMARY_SECTIONS)
        penalty = 0.0 if p["section"] in prim else 0.015
        return -(float(masked_sims[j]) - penalty)

    ranked = sorted(above.tolist(), key=_rank_key)[:limit]

    results: list[dict] = []
    for j in ranked:
        p = paras[j]
        sid = p["src"] if is_v4 else "jtc"
        uid = str(p["unit"]) if is_v4 else str(p["ch"])
        src_info = available_sources[sid]
        unit_info = units_by_src[sid][uid]
        ch_num = int(uid) if uid.isdigit() else unit_info.get("order", 0)
        snippet = p.get("snippet", "") if src_info.get("redistributable_text", False) else ""

        results.append(
            {
                "pid": p["pid"],
                "src": sid,
                "sourceTitle": src_info.get("short_title", src_info["title"]),
                "sourceAbbrev": src_info.get("abbrev", sid.upper()),
                "unit": uid,
                "unitLabel": unit_info.get("label", f"Chapter {ch_num}"),
                "ch": ch_num,
                "chTitle": unit_info["title"],
                "p": p["p"],
                "section": p["section"],
                "heading": p.get("heading", ""),
                "snippet": snippet,
                "url": f"{src_info['base_url']}/{unit_info['slug']}?lang=eng&id={p['p']}#{p['p']}",
                "matchType": "conceptual",
                "cite": "",
                "origin": "semantic",
                "span": 0,
                "score": round(float(masked_sims[j]), 3),
                "matchedKeys": [],
                "isChFallback": False,
            }
        )

    return {
        "query": query,
        "mode": "semantic",
        "model": meta["model"],
        "min_score": threshold,
        "abstained": False,
        "reason": "",
        "results": results,
    }


@functions_framework.http
def search(request: Request):
    """HTTP Cloud Run Function handler for health check (GET) and live semantic search (POST)."""
    headers = _cors_headers(request.headers.get("Origin"))

    if request.method == "OPTIONS":
        return ("", 204, headers)

    if request.method == "GET":
        raw_st = load_index_state()
        st = raw_st if "source_masks" in raw_st else _normalize_state(raw_st["meta"], raw_st["mat"])
        meta = st["meta"]
        min_score = float(os.environ.get("MIN_SCORE", DEFAULT_MIN_SCORE))
        return (
            jsonify(
                {
                    "status": "ok",
                    "phase": 4 if st["is_v4"] else 3,
                    "model": meta["model"],
                    "dim": meta["dim"],
                    "paragraphs": meta["count"],
                    "sources": list(st["sources"].keys()),
                    "counts_by_source": meta.get("counts_by_source", {"jtc": meta["count"]}),
                    "min_score": min_score,
                }
            ),
            200,
            headers,
        )

    if request.method != "POST":
        return (jsonify({"error": "Method not allowed. Use POST."}), 405, headers)

    expected_token = os.environ.get("API_ACCESS_TOKEN", "").strip()
    if expected_token:
        provided = (request.headers.get("X-Study-Token") or "").strip()
        if not provided or not hmac.compare_digest(provided, expected_token):
            return (jsonify({"error": "Unauthorized. Missing or invalid X-Study-Token."}), 401, headers)

    fwd = request.headers.get("X-Forwarded-For", "")
    client_ip = (fwd.split(",")[0].strip() if fwd else request.remote_addr) or "unknown"
    if not _check_rate_limit(client_ip):
        return (
            jsonify({"error": "Rate limit exceeded. Please wait a moment and try again."}),
            429,
            headers,
        )

    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query") or "").strip()
    if len(query) < MIN_QUERY_CHARS:
        return (
            jsonify({"error": f"Query must be at least {MIN_QUERY_CHARS} characters."}),
            400,
            headers,
        )
    if len(query) > MAX_QUERY_CHARS:
        return (
            jsonify({"error": f"Query exceeds maximum length of {MAX_QUERY_CHARS} characters."}),
            400,
            headers,
        )

    try:
        limit = int(payload.get("limit", DEFAULT_LIMIT))
    except (TypeError, ValueError):
        limit = DEFAULT_LIMIT
    limit = max(1, min(limit, MAX_LIMIT))

    sources = payload.get("sources")
    exclude_sources = payload.get("exclude_sources")
    exclude_unit = payload.get("exclude_unit")
    if sources is not None and not isinstance(sources, list):
        return (jsonify({"error": "'sources' must be a list of source IDs."}), 400, headers)
    if exclude_sources is not None and not isinstance(exclude_sources, list):
        return (jsonify({"error": "'exclude_sources' must be a list of source IDs."}), 400, headers)

    try:
        result = semantic_search(
            query,
            limit=limit,
            sources=sources,
            exclude_sources=exclude_sources,
            exclude_unit=str(exclude_unit) if exclude_unit else None,
        )
    except ValueError as exc:
        return (jsonify({"error": str(exc)}), 400, headers)
    except Exception as exc:
        return (
            jsonify({"error": f"Semantic search failed: {type(exc).__name__}"}),
            500,
            headers,
        )

    return (jsonify(result), 200, headers)
