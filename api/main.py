"""Phase 3 Google Cloud Run Function — live semantic search over Jesus the Christ.

Entry point: `search` (HTTP Cloud Run Function via functions-framework).
Run locally:
    .venv/bin/functions-framework --source api/main.py --target search --port 8080

Deploy to Google Cloud Run functions (Gen 2):
    gcloud run deploy jtc-semantic-search \
      --source api \
      --function search \
      --base-image python313 \
      --region us-central1 \
      --memory 512Mi \
      --allow-unauthenticated \
      --set-secrets GEMINI_API_KEY=GEMINI_API_KEY:latest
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


def load_index_state(data_dir: Path | None = None) -> dict:
    """Load normalized float32 embedding matrix + metadata once per container lifetime."""
    global _STATE
    if _STATE is not None and data_dir is None:
        return _STATE

    base = data_dir or Path(os.environ.get("JTC_DATA_DIR", str(_DATA_DIR)))
    npy_path = base / "jtc_embeddings.npy"
    meta_path = base / "jtc_metadata.json"

    if not npy_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing Phase 3 bundle in {base}. Run `.venv/bin/python src/export_phase3_bundle.py` first."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mat = np.load(npy_path).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.where(norms == 0, 1.0, norms)

    state = {"meta": meta, "mat": mat}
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


def semantic_search(
    query: str,
    *,
    limit: int = DEFAULT_LIMIT,
    min_score: float | None = None,
    state: dict | None = None,
    embed_fn: Callable[[str, str, int], np.ndarray] | None = None,
) -> dict:
    """Execute live cosine-similarity search against all 1,626 Jesus the Christ paragraphs."""
    st = state or load_index_state()
    meta = st["meta"]
    mat: np.ndarray = st["mat"]
    threshold = (
        min_score
        if min_score is not None
        else float(os.environ.get("MIN_SCORE", DEFAULT_MIN_SCORE))
    )

    embedder = embed_fn or embed_query
    q_vec = embedder(query, meta["model"], int(meta["dim"]))
    sims = mat @ q_vec

    above = np.flatnonzero(sims >= threshold)
    if above.size == 0:
        return {
            "query": query,
            "mode": "semantic",
            "model": meta["model"],
            "min_score": threshold,
            "abstained": True,
            "reason": "No high-confidence conceptual match found in Jesus the Christ for that query.",
            "results": [],
        }

    paras = meta["paragraphs"]
    chapters = meta["chapters"]
    base_url = meta["base_url"]

    # Light body preference (-0.015 on Notes) for ranking while reporting exact cosine similarity
    ranked = sorted(
        above.tolist(),
        key=lambda j: -(
            float(sims[j]) - (0.015 if paras[j]["section"] == "notes" else 0.0)
        ),
    )[:limit]

    results: list[dict] = []
    for j in ranked:
        p = paras[j]
        ch_num = p["ch"]
        ch_info = chapters[str(ch_num)]
        results.append(
            {
                "pid": p["pid"],
                "ch": ch_num,
                "chTitle": ch_info["title"],
                "p": p["p"],
                "section": p["section"],
                "heading": p.get("heading", ""),
                "snippet": p["snippet"],
                "url": f"{base_url}/{ch_info['slug']}?lang=eng&id={p['p']}#{p['p']}",
                "matchType": "conceptual",
                "cite": "",
                "origin": "semantic",
                "span": 0,
                "score": round(float(sims[j]), 3),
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
        st = load_index_state()
        meta = st["meta"]
        min_score = float(os.environ.get("MIN_SCORE", DEFAULT_MIN_SCORE))
        return (
            jsonify(
                {
                    "status": "ok",
                    "phase": 3,
                    "model": meta["model"],
                    "dim": meta["dim"],
                    "paragraphs": meta["count"],
                    "min_score": min_score,
                }
            ),
            200,
            headers,
        )

    if request.method != "POST":
        return (jsonify({"error": "Method not allowed. Use POST."}), 405, headers)

    # Optional personal study access token check
    expected_token = os.environ.get("API_ACCESS_TOKEN", "").strip()
    if expected_token:
        provided = (request.headers.get("X-Study-Token") or "").strip()
        if not provided or not hmac.compare_digest(provided, expected_token):
            return (jsonify({"error": "Unauthorized. Missing or invalid X-Study-Token."}), 401, headers)

    # Per-IP rate limiting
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

    try:
        result = semantic_search(query, limit=limit)
    except Exception as exc:
        return (
            jsonify({"error": f"Semantic search failed: {type(exc).__name__}"}),
            500,
            headers,
        )

    return (jsonify(result), 200, headers)
