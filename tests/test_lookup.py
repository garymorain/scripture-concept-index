"""Tests for src/lookup.py against the built library_index.json (Schema v4.0)."""

from pathlib import Path

import pytest

from lookup import JTCIndex, LibraryIndex

INDEX_PATH = Path("data/index/library_index.json")


@pytest.mark.skipif(not INDEX_PATH.exists(), reason="library_index.json not built yet")
def test_lookup_famous_gospel_verses():
    idx = JTCIndex.load(INDEX_PATH)

    # Sermon on the Mount - Beatitudes -> JTC Chapter 17
    res = idx.search("Matthew 5:3", sources=["jtc"])
    assert not res["abstained"]
    assert any(r.chapter == 17 for r in res["results"][:3])
    assert res["results"][0].url.startswith(
        "https://www.churchofjesuschrist.org/study/manual/jesus-the-christ/chapter-"
    )

    # Nativity -> JTC Chapter 8
    res_luke = idx.search("Luke 2:7", sources=["jtc"])
    assert not res_luke["abstained"]
    assert any(r.chapter == 8 for r in res_luke["results"][:3])

    # John 3:16 (Nicodemus / Atonement)
    res_john = idx.search("jn 3:16", sources=["jtc"])
    assert not res_john["abstained"]
    assert len(res_john["results"]) > 0


@pytest.mark.skipif(not INDEX_PATH.exists(), reason="library_index.json not built yet")
def test_lookup_abstains_on_out_of_scope():
    idx = LibraryIndex.load(INDEX_PATH)

    for q in [
        "Genesis 1:1",
        "Alma 32:21",
        "Doctrine and Covenants 89:18",
        "How do I bake sourdough bread?",
    ]:
        res = idx.search(q)
        assert res["abstained"] is True
        assert res["results"] == []


@pytest.mark.skipif(not INDEX_PATH.exists(), reason="library_index.json not built yet")
def test_lookup_range_and_chapter_queries():
    idx = JTCIndex.load(INDEX_PATH)

    res_range = idx.search("Matt. 5:3–12", sources=["jtc"])
    assert not res_range["abstained"]
    assert res_range["results"][0].chapter == 17

    res_ch = idx.search("Luke 15", sources=["jtc"])
    assert not res_ch["abstained"]
    # Parables of lost sheep / coin / prodigal son -> Chapter 27
    assert any(r.chapter == 27 for r in res_ch["results"][:3])


@pytest.mark.skipif(not INDEX_PATH.exists(), reason="library_index.json not built yet")
def test_lookup_third_nephi_ministry():
    idx = JTCIndex.load(INDEX_PATH)

    res = idx.search("3 Nephi 12:48", sources=["jtc"])
    assert not res["abstained"]
    assert any(r.chapter == 17 for r in res["results"][:3])

    res_3 = idx.search("3 Ne 12:3", sources=["jtc"])
    assert not res_3["abstained"]
    chapters = {r.chapter for r in res_3["results"]}
    assert 17 in chapters
    assert 39 in chapters

    # 3 Nephi 11:7 (Father's introduction) -> Ch 4 & Ch 39
    res_11 = idx.search("3 Nephi 11:7", sources=["jtc"])
    assert not res_11["abstained"]
    assert {r.chapter for r in res_11["results"]}.issuperset({4, 39})

    # 3 Nephi 28:6 (Three Nephites) -> Ch 39
    res_28 = idx.search("3 Nephi 28:6", sources=["jtc"])
    assert not res_28["abstained"]
    assert any(r.chapter == 39 for r in res_28["results"][:3])

    # Invalid verse (3 Nephi 11 has 41 verses)
    res_out = idx.search("3 Nephi 11:48")
    assert res_out["abstained"] is True


@pytest.mark.skipif(not INDEX_PATH.exists(), reason="library_index.json not built yet")
def test_lookup_joseph_smith_matthew():
    idx = JTCIndex.load(INDEX_PATH)

    # Direct verse citation in Chapter 32 (p7) + chapter-level ref in Chapter 32 (p1)
    res_27 = idx.search("Joseph Smith -- Matthew 1:27", sources=["jtc"])
    assert not res_27["abstained"]
    assert res_27["results"][0].chapter == 32
    assert res_27["results"][0].paragraph_id == "p7"

    # Direct verse citation in Chapter 41 (p57)
    res_31 = idx.search("JS-M 1:31", sources=["jtc"])
    assert not res_31["abstained"]
    assert res_31["results"][0].chapter == 41
    assert res_31["results"][0].paragraph_id == "p57"

    # Bare book query ("Joseph Smith -- Matthew") surfaces both Ch 32 and Ch 41
    res_all = idx.search("Joseph Smith -- Matthew", sources=["jtc"])
    assert not res_all["abstained"]
    chapters = {r.chapter for r in res_all["results"]}
    assert 32 in chapters
    assert 41 in chapters


@pytest.mark.skipif(not INDEX_PATH.exists(), reason="library_index.json not built yet")
def test_lookup_phase2_conceptual_and_hybrid():
    idx = JTCIndex.load(INDEX_PATH)

    # Unindexed Phase 1 verses resolve via JTC conceptual matches
    for query, expected_ch in [
        ("Matt 27:12", 34),
        ("Mark 14:60", 34),
        ("Luke 9:25", 22),
        ("John 5:39", 15),
        ("JS-M 1:13", 32),
    ]:
        res = idx.search(query, limit=5, sources=["jtc"])
        assert not res["abstained"], f"{query} unexpectedly abstained"
        assert res["results"][0].chapter == expected_ch
        assert res["results"][0].match_type == "conceptual"
        assert res["results"][0].score is not None and res["results"][0].score >= 0.685

    # Hybrid score re-ranking promotes jtc:23:p3 (quoting Peter's "three tabernacles" words)
    # to #1 and clusters nearby body paragraphs p1 + p3 into one card ("p1, p3")
    res_mk9 = idx.search("Mark 9:5", limit=5, sources=["jtc"])
    assert not res_mk9["abstained"]
    assert res_mk9["results"][0].pid == "jtc:23:p3"
    assert res_mk9["results"][0].paragraph_range == "p1, p3"
    assert res_mk9["results"][0].url.endswith("chapter-23?lang=eng&id=p1%2Cp3#p1")
    assert set(res_mk9["results"][0].merged_match_types or []) == {"exact", "conceptual"}

    # High-confidence conceptual match in Ch 33 surfaces alongside exact Ch 16 on John 14:6
    res_j14 = idx.search("John 14:6", limit=5, sources=["jtc"])
    assert {r.chapter for r in res_j14["results"][:2]} == {16, 33}

    # Match-type filtering works cleanly (splitting merged clusters by filter)
    res_exact_only = idx.search("Mark 9:5", limit=10, match_type="exact", sources=["jtc"])
    assert all(r.match_type == "exact" for r in res_exact_only["results"])
    assert len(res_exact_only["results"]) >= 2
    res_conc_only = idx.search("Mark 9:5", limit=10, match_type="conceptual", sources=["jtc"])
    assert all(r.match_type == "conceptual" for r in res_conc_only["results"])
    assert res_conc_only["results"][0].pid == "jtc:23:p3"

    # Close body paragraphs cluster into ranges (when >3 segments) or comma lists (<=3 segments)
    res_3ne = idx.search("3 Nephi 12:1", limit=10, sources=["jtc"])
    ch17_hits = [r for r in res_3ne["results"] if r.chapter == 17]
    assert len(ch17_hits) == 1
    assert ch17_hits[0].paragraph_range == "p1–p2"
    assert ch17_hits[0].url.endswith("chapter-17?lang=eng&id=p1-p2#p1")
    ch39_ranges = [r.paragraph_range for r in res_3ne["results"] if r.chapter == 39]
    assert ch39_ranges == ["p27", "p8–p17"]

    # Matt 27:12: p19 + p21–p23 (2 segments <= 3) -> comma-separated highlight URL
    res_m27 = idx.search("Matt 27:12", limit=10, sources=["jtc"])
    assert res_m27["results"][0].chapter == 34
    assert res_m27["results"][0].paragraph_range == "p19, p21–p23"
    assert res_m27["results"][0].url.endswith("chapter-34?lang=eng&id=p19%2Cp21-p23#p19")

    # Luke 15:11: p9, p12, p14–p15 (3 segments <= 3)
    res_l15 = idx.search("Luke 15:11", limit=10, sources=["jtc"])
    assert res_l15["results"][0].chapter == 27
    assert res_l15["results"][0].paragraph_range == "p9, p12, p14–p15"
    assert res_l15["results"][0].url.endswith("chapter-27?lang=eng&id=p9%2Cp12%2Cp14-p15#p9")

    # Matt 26:39: p33–p35 consecutive exact + conceptual hybrid range
    res_m26 = idx.search("Matt 26:39", limit=10, sources=["jtc"])
    assert res_m26["results"][0].chapter == 33
    assert res_m26["results"][0].paragraph_range == "p33–p35"
    assert set(res_m26["results"][0].merged_match_types or []) == {"exact", "conceptual"}
