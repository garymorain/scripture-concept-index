"""Tests for src/lookup.py against the built jtc_index.json."""

from pathlib import Path

import pytest

from lookup import JTCIndex

INDEX_PATH = Path("data/index/jtc_index.json")


@pytest.mark.skipif(not INDEX_PATH.exists(), reason="jtc_index.json not built yet")
def test_lookup_famous_gospel_verses():
    idx = JTCIndex.load(INDEX_PATH)

    # Sermon on the Mount - Beatitudes -> Chapter 17
    res = idx.search("Matthew 5:3")
    assert not res["abstained"]
    assert any(r.chapter == 17 for r in res["results"][:3])
    assert res["results"][0].url.startswith(
        "https://www.churchofjesuschrist.org/study/manual/jesus-the-christ/chapter-"
    )

    # Nativity -> Chapter 8
    res_luke = idx.search("Luke 2:7")
    assert not res_luke["abstained"]
    assert any(r.chapter == 8 for r in res_luke["results"][:3])

    # John 3:16 (Nicodemus / Atonement)
    res_john = idx.search("jn 3:16")
    assert not res_john["abstained"]
    assert len(res_john["results"]) > 0


@pytest.mark.skipif(not INDEX_PATH.exists(), reason="jtc_index.json not built yet")
def test_lookup_abstains_on_non_gospel_and_out_of_scope():
    idx = JTCIndex.load(INDEX_PATH)

    for q in [
        "1 John 4:8",
        "Alma 32:21",
        "Doctrine and Covenants 89:18",
        "How do I bake sourdough bread?",
    ]:
        res = idx.search(q)
        assert res["abstained"] is True
        assert res["results"] == []


@pytest.mark.skipif(not INDEX_PATH.exists(), reason="jtc_index.json not built yet")
def test_lookup_range_and_chapter_queries():
    idx = JTCIndex.load(INDEX_PATH)

    res_range = idx.search("Matt. 5:3–12")
    assert not res_range["abstained"]
    assert res_range["results"][0].chapter == 17

    res_ch = idx.search("Luke 15")
    assert not res_ch["abstained"]
    # Parables of lost sheep / coin / prodigal son -> Chapter 27
    assert any(r.chapter == 27 for r in res_ch["results"][:3])


@pytest.mark.skipif(not INDEX_PATH.exists(), reason="jtc_index.json not built yet")
def test_lookup_third_nephi_sermon_on_the_mount():
    idx = JTCIndex.load(INDEX_PATH)

    res = idx.search("3 Nephi 12:48")
    assert not res["abstained"]
    assert any(r.chapter == 17 for r in res["results"][:3])

    res_3 = idx.search("3 Ne 12:3")
    assert not res_3["abstained"]
    # Cited in both Chapter 17 (Sermon on the Mount) and Chapter 39 (Western Hemisphere)
    chapters = {r.chapter for r in res_3["results"]}
    assert 17 in chapters
    assert 39 in chapters

    res_out = idx.search("3 Nephi 11:48")
    assert res_out["abstained"] is True

