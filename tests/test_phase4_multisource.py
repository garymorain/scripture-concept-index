"""Tests for Phase 4 multi-source Schema v4.0, copyright guardrails, lookup filtering, and API v4."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from flask import Flask

from adapters.base import CitationOccurrence, DocumentParagraph, UnitRecord
from adapters.jtc import JTC_CONFIG
from adapters.ntsm import NTSM_CONFIG
from build_index import build_library_index
from lookup import LibraryIndex
from ref_parser import Citation
from verify_index import verify_index_offline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
import main as api_main  # noqa: E402


def _build_synthetic_v4_index() -> dict:
    units_by_source = {
        "jtc": {
            "17": UnitRecord(
                source_id="jtc",
                unit_id="17",
                slug="chapter-17",
                title="The Sermon on the Mount",
                label="Chapter 17",
                order=17,
            )
        },
        "ntsm": {
            "17": UnitRecord(
                source_id="ntsm",
                unit_id="17",
                slug="introduction-to-matthew/chapter-3",
                title="Matthew 5–7",
                label="Chapter 3",
                order=3,
            )
        },
    }
    cit_m53 = Citation(book="Matt", raw="Matthew 5:3", verses=("Matt 5:3",), source="href")
    paras_by_source = {
        "jtc": [
            DocumentParagraph(
                source_id="jtc",
                unit_id="17",
                slug="chapter-17",
                unit_title="The Sermon on the Mount",
                unit_label="Chapter 17",
                paragraph_id="p2",
                section="body",
                heading="The Beatitudes",
                text="Blessed are the poor in spirit.",
                snippet="Blessed are the poor in spirit.",
                base_url=JTC_CONFIG.base_url,
                citations=[CitationOccurrence(citation=cit_m53, origin="inline")],
            )
        ],
        "ntsm": [
            DocumentParagraph(
                source_id="ntsm",
                unit_id="17",
                slug="introduction-to-matthew/chapter-3",
                unit_title="Matthew 5–7",
                unit_label="Chapter 3",
                paragraph_id="p3",
                section="commentary",
                heading="Matthew 5:3. “Blessed Are the Poor in Spirit”",
                text="Confidential local text that must never be exported.",
                snippet="SHOULD NEVER APPEAR EVEN IF SET",
                base_url=NTSM_CONFIG.base_url,
                citations=[CitationOccurrence(citation=cit_m53, origin="heading_scope")],
            )
        ],
    }
    return build_library_index(
        {"jtc": JTC_CONFIG, "ntsm": NTSM_CONFIG},
        units_by_source,
        paras_by_source,
    )


def test_v4_copyright_guardrail_and_cross_source_clustering_isolation(tmp_path):
    idx_data = _build_synthetic_v4_index()
    assert idx_data["meta"]["schema_version"] == "4.0"
    assert idx_data["meta"]["phase"] == 4

    # JTC keeps snippet; NTSM strips snippet completely even if accidentally populated
    assert idx_data["paragraphs"]["jtc:17:p2"]["snippet"] == "Blessed are the poor in spirit."
    assert "snippet" not in idx_data["paragraphs"]["ntsm:17:p3"]

    # Offline verifier passes cleanly
    idx_path = tmp_path / "library_index.json"
    idx_path.write_text(json.dumps(idx_data), encoding="utf-8")
    errors, _ = verify_index_offline(idx_path, html_dirs={})
    assert errors == []

    # Injecting a leaked snippet into a non-redistributable source MUST fail verify_index_offline
    bad_data = json.loads(json.dumps(idx_data))
    bad_data["paragraphs"]["ntsm:17:p3"]["snippet"] = "Leaked copyrighted prose"
    bad_path = tmp_path / "bad_index.json"
    bad_path.write_text(json.dumps(bad_data), encoding="utf-8")
    bad_errors, _ = verify_index_offline(bad_path, html_dirs={})
    assert any("Copyright guardrail violation" in e for e in bad_errors)

    # Even though both share unit_id="17" and adjacent p2/p3, clustering MUST NOT merge across sources!
    idx = LibraryIndex(idx_data)
    res_all = idx.search("Matt 5:3")
    assert len(res_all["results"]) == 2
    assert {r.source_id for r in res_all["results"]} == {"jtc", "ntsm"}

    # Source allowlist & denylist filtering
    res_ntsm = idx.search("Matt 5:3", sources=["ntsm"])
    assert [r.pid for r in res_ntsm["results"]] == ["ntsm:17:p3"]
    assert res_ntsm["results"][0].snippet == ""

    res_excl_jtc = idx.search("Matt 5:3", exclude_sources=["jtc"])
    assert [r.pid for r in res_excl_jtc["results"]] == ["ntsm:17:p3"]

    res_excl_unit = idx.search("Matt 5:3", exclude_unit="jtc:17")
    assert [r.pid for r in res_excl_unit["results"]] == ["ntsm:17:p3"]


def test_api_v4_unified_matrix_source_filtering_and_copyright():
    mat = np.array(
        [
            [0.95, 0.3122, 0.0, 0.0],  # jtc:19:p37
            [0.90, 0.4359, 0.0, 0.0],  # ntsm:5:p12
            [0.0, 0.0, 1.0, 0.0],      # ntsm:29:p51
        ],
        dtype=np.float32,
    )
    meta = {
        "schema_version": "4.0",
        "phase": 4,
        "model": "gemini-embedding-001",
        "dim": 4,
        "task_type_query": "RETRIEVAL_QUERY",
        "count": 3,
        "counts_by_source": {"jtc": 1, "ntsm": 2},
        "sources": {
            "jtc": JTC_CONFIG.to_dict(),
            "ntsm": NTSM_CONFIG.to_dict(),
        },
        "units": {
            "jtc": {"19": {"slug": "chapter-19", "title": "Parables", "label": "Chapter 19", "order": 19}},
            "ntsm": {
                "5": {"slug": "introduction-to-matthew/chapter-5", "title": "Matthew 13–15", "label": "Chapter 5", "order": 5},
                "29": {"slug": "acts/chapter-29-acts-1-2", "title": "Acts 1–2", "label": "Chapter 29", "order": 29},
            },
        },
        "paragraphs": [
            {"pid": "jtc:19:p37", "src": "jtc", "unit": "19", "p": "p37", "section": "body", "heading": "Parables", "snippet": "Why He taught in parables..."},
            {"pid": "ntsm:5:p12", "src": "ntsm", "unit": "5", "p": "p12", "section": "commentary", "heading": "Matthew 13:10–17. Why Teach in Parables?"},
            {"pid": "ntsm:29:p51", "src": "ntsm", "unit": "29", "p": "p51", "section": "commentary", "heading": "Acts 2:38. Repent, and Be Baptized"},
        ],
    }
    state = api_main._normalize_state(meta, mat)
    q_parables = lambda q, m, d: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # All sources returns both JTC and NTSM ranked by score
    res_all = api_main.semantic_search("Why parables?", state=state, embed_fn=q_parables)
    assert [r["pid"] for r in res_all["results"]] == ["jtc:19:p37", "ntsm:5:p12"]
    assert res_all["results"][0]["snippet"] == "Why He taught in parables..."
    assert res_all["results"][1]["snippet"] == ""

    # Exclude current source ('jtc') returns only NTSM
    res_no_jtc = api_main.semantic_search(
        "Why parables?", exclude_sources=["jtc"], state=state, embed_fn=q_parables
    )
    assert [r["pid"] for r in res_no_jtc["results"]] == ["ntsm:5:p12"]

    # Exclude specific unit ('jtc:19') returns only NTSM
    res_no_unit = api_main.semantic_search(
        "Why parables?", exclude_unit="jtc:19", state=state, embed_fn=q_parables
    )
    assert [r["pid"] for r in res_no_unit["results"]] == ["ntsm:5:p12"]

    # Unknown source raises ValueError (HTTP 400 in handler)
    with pytest.raises(ValueError):
        api_main.semantic_search("Why parables?", sources=["unknown_book"], state=state, embed_fn=q_parables)

    # HTTP handler returns 400 for unknown source and 200 with phase=4 on GET
    app = Flask(__name__)
    api_main._RATE_BUCKETS.clear()
    orig_state = api_main._STATE
    orig_embed = api_main.embed_query
    try:
        api_main._STATE = state
        api_main.embed_query = q_parables
        with app.test_request_context("/", method="GET"):
            from flask import request
            body, status, _ = api_main.search(request)
            assert status == 200
            payload = body.get_json()
            assert payload["phase"] == 4
            assert set(payload["sources"]) == {"jtc", "ntsm"}

        with app.test_request_context("/", method="POST", json={"query": "Why parables?", "sources": ["bogus"]}):
            from flask import request
            _, status, _ = api_main.search(request)
            assert status == 400

        with app.test_request_context("/", method="POST", json={"query": "Why parables?", "exclude_sources": ["jtc"]}):
            from flask import request
            body, status, _ = api_main.search(request)
            assert status == 200
            assert [r["pid"] for r in body.get_json()["results"]] == ["ntsm:5:p12"]
    finally:
        api_main._STATE = orig_state
        api_main.embed_query = orig_embed


@pytest.mark.skipif(not Path("data/index/library_index.json").exists(), reason="library_index.json not built yet")
def test_live_library_index_multisource_queries():
    idx = LibraryIndex.load(Path("data/index/library_index.json"))
    assert idx.is_v4 is True
    assert set(idx.sources.keys()) == {"jtc", "ntsm", "shnt", "jst"}

    # Acts 2:38 resolves cleanly to NTSM/SHNT with no snippet text
    res_acts = idx.search("Acts 2:38", limit=5)
    assert not res_acts["abstained"]
    assert any(r.source_id == "ntsm" and r.unit_id == "29" and r.snippet == "" for r in res_acts["results"])

    # Matthew 5:3 returns JTC, NTSM, and SHNT
    res_m53 = idx.search("Matthew 5:3", limit=15)
    assert {"jtc", "ntsm", "shnt"}.issubset({r.source_id for r in res_m53["results"]})

    # JST pinpoint alignment: KJV Matt 5:19 maps directly to JST Matt 5:21 with zero snippet
    res_jst = idx.search("Matthew 5:19", sources=["jst"], limit=5)
    assert not res_jst["abstained"]
    assert res_jst["results"][0].pid == "jst:matt-5:p21"
    assert res_jst["results"][0].snippet == ""

    # SHNT-only lookup returns clean Q&A heading with zero snippet
    res_shnt = idx.search("Matthew 5:13", sources=["shnt"], limit=5)
    assert not res_shnt["abstained"]
    assert all(r.source_id == "shnt" and r.snippet == "" for r in res_shnt["results"])
    assert any("salt" in r.heading.lower() for r in res_shnt["results"])

    # Romans 8:28 and Revelation 21:4 resolve in NTSM
    for ref, expected_unit in [("Romans 8:28", "36"), ("1 Cor 15:20", "40"), ("Rev 21:4", "56")]:
        res = idx.search(ref, limit=5)
        assert not res["abstained"], f"{ref} unexpectedly abstained"
        assert any(r.source_id == "ntsm" and r.unit_id == expected_unit for r in res["results"])
