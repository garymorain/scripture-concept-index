"""Unit tests for Phase 3 Google Cloud Run Function (api/main.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from flask import Flask

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

import main as api_main  # noqa: E402


@pytest.fixture
def synthetic_state():
    mat = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # Ch 19:p37 (parables)
            [0.0, 1.0, 0.0, 0.0],  # Ch 33:p17 (troubled heart)
            [0.0, 0.0, 1.0, 0.0],  # Ch 36:p1  (spirit world)
        ],
        dtype=np.float32,
    )
    meta = {
        "schema_version": "3.0",
        "model": "gemini-embedding-001",
        "dim": 4,
        "task_type_query": "RETRIEVAL_QUERY",
        "base_url": "https://www.churchofjesuschrist.org/study/manual/jesus-the-christ",
        "count": 3,
        "chapters": {
            "19": {"slug": "chapter-19", "title": "Parables"},
            "33": {"slug": "chapter-33", "title": "The Last Supper"},
            "36": {"slug": "chapter-36", "title": "In the Realm of Disembodied Spirits"},
        },
        "paragraphs": [
            {"pid": "19:p37", "ch": 19, "p": "p37", "section": "body", "heading": "Parables", "snippet": "Why He taught in parables..."},
            {"pid": "33:p17", "ch": 33, "p": "p17", "section": "body", "heading": "Discourse", "snippet": "Let not your heart be troubled..."},
            {"pid": "36:p1", "ch": 36, "p": "p1", "section": "body", "heading": "Spirit World", "snippet": "Preaching to spirits in prison..."},
        ],
    }
    return {"meta": meta, "mat": mat}


def test_semantic_search_returns_top_match_and_abstains_below_threshold(synthetic_state):
    # Query vector aligned with Ch 19:p37 (cosine = 0.90)
    res = api_main.semantic_search(
        "Why did Jesus speak in parables?",
        min_score=0.62,
        state=synthetic_state,
        embed_fn=lambda q, m, d: np.array([0.90, 0.4359, 0.0, 0.0], dtype=np.float32),
    )
    assert res["abstained"] is False
    assert len(res["results"]) == 1
    assert res["results"][0]["pid"] == "19:p37"
    assert res["results"][0]["matchType"] == "conceptual"
    assert res["results"][0]["score"] == 0.9
    assert res["results"][0]["url"].endswith("chapter-19?lang=eng&id=p37#p37")

    # Off-topic query vector orthogonal to all JTC paragraphs -> abstains
    res_neg = api_main.semantic_search(
        "What is the best sourdough bread recipe?",
        min_score=0.62,
        state=synthetic_state,
        embed_fn=lambda q, m, d: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )
    assert res_neg["abstained"] is True
    assert res_neg["results"] == []


def test_http_handler_cors_health_validation_and_token(monkeypatch, synthetic_state):
    app = Flask(__name__)
    monkeypatch.setattr(api_main, "_STATE", synthetic_state)
    monkeypatch.setattr(
        api_main,
        "embed_query",
        lambda q, m, d: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    )
    api_main._RATE_BUCKETS.clear()

    # 1. GET health check with allowed Origins (custom domain + github.io)
    for origin in ("https://jtc.garymorain.com", "https://garymorain.github.io"):
        with app.test_request_context("/", method="GET", headers={"Origin": origin}):
            body, status, headers = api_main.search(_get_req())
            assert status == 200
            assert headers["Access-Control-Allow-Origin"] == origin
            assert body.get_json()["status"] == "ok"

    # 2. OPTIONS preflight
    with app.test_request_context("/", method="OPTIONS", headers={"Origin": "https://jtc.garymorain.com"}):
        _, status, headers = api_main.search(_get_req())
        assert status == 204
        assert headers["Access-Control-Allow-Origin"] == "https://jtc.garymorain.com"

    # 3. POST short query -> 400
    with app.test_request_context("/", method="POST", json={"query": "hi"}):
        _, status, _ = api_main.search(_get_req())
        assert status == 400

    # 4. POST with API_ACCESS_TOKEN enforced
    monkeypatch.setenv("API_ACCESS_TOKEN", "secret-study-key")
    with app.test_request_context("/", method="POST", json={"query": "Do not let your hearts be troubled"}):
        _, status, _ = api_main.search(_get_req())
        assert status == 401

    with app.test_request_context(
        "/",
        method="POST",
        headers={"X-Study-Token": "secret-study-key"},
        json={"query": "Do not let your hearts be troubled"},
    ):
        body, status, _ = api_main.search(_get_req())
        assert status == 200
        data = body.get_json()
        assert data["abstained"] is False
        assert data["results"][0]["pid"] == "33:p17"


def _get_req():
    from flask import request
    return request
