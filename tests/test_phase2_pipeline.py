"""Unit tests for Phase 2 scripture parsing and embedding text formatting."""

import numpy as np

from embed_corpus import (
    compress_verse_refs,
    format_jtc_document,
    format_verse_queries,
    l2_normalize,
)
from parse_scriptures import parse_chapter_html


SAMPLE_SCRIPTURE_HTML = """
<html><body>
  <header>
    <p class="study-summary">Christ is born of Mary<sup class="marker" data-value="a"></sup>—Our Lord is named Jesus.</p>
  </header>
  <div class="body-block">
    <p class="verse" id="p1"><span class="verse-number">1 </span>The book of the generation of Jesus Christ, the son of <a class="study-note-ref" href="#note1_a"><sup class="marker" data-value="a"></sup>David</a>.</p>
    <p class="verse" id="p2"><span class="verse-number">2 </span>And <a class="study-note-ref" href="#note2_a"><sup class="marker" data-value="a"></sup>Abraham</a> begat Isaac.</p>
  </div>
</body></html>
"""


def test_parse_scriptures_cleans_footnote_markers():
    # Use 3 Ne 30 (which has exactly 2 verses in SCRIPTURE_CHAPTER_VERSES)
    recs = parse_chapter_html(SAMPLE_SCRIPTURE_HTML, "3 Ne", 30)
    assert len(recs) == 2
    assert recs[0].key == "3 Ne 30:1"
    assert recs[0].text == "The book of the generation of Jesus Christ, the son of David."
    assert recs[0].chapter_summary == "Christ is born of Mary—Our Lord is named Jesus."
    assert recs[1].key == "3 Ne 30:2"
    assert recs[1].text == "And Abraham begat Isaac."


def test_compress_verse_refs_groups_contiguous_ranges():
    cited = ["Matt 5:3", "Matt 5:4", "Matt 5:5", "Matt 5:8", "Luke 6:20", "Luke 6:21"]
    out = compress_verse_refs(cited, ["Matt 5"])
    assert "Matt 5:3-5,8" in out
    assert "Luke 6:20-21" in out
    assert "Matt 5" in out


def test_format_jtc_document_includes_synthetic_header():
    row = {
        "chapter": 17,
        "chapter_title": "The Sermon on the Mount",
        "heading": "The Beatitudes",
        "section": "body",
        "cited_verses": ["Matt 5:3", "Matt 5:4"],
        "cited_chapters": [],
        "text": "Blessed are the poor in spirit.",
    }
    doc = format_jtc_document(row)
    assert doc.startswith(
        "Chapter 17: The Sermon on the Mount | Topic: The Beatitudes | Verses: Matt 5:3-4\n"
    )
    assert doc.endswith("Blessed are the poor in spirit.")


def test_format_verse_queries_adds_neighbor_context_within_chapter():
    rows = [
        {"key": "Matt 27:11", "book": "Matt", "book_full": "Matthew", "chapter": 27, "verse": 11, "text": "Jesus stood before the governor."},
        {"key": "Matt 27:12", "book": "Matt", "book_full": "Matthew", "chapter": 27, "verse": 12, "text": "He answered nothing."},
        {"key": "Matt 27:13", "book": "Matt", "book_full": "Matthew", "chapter": 27, "verse": 13, "text": "Then said Pilate unto him."},
    ]
    queries = dict(format_verse_queries(rows))
    assert "Matthew 27:12: He answered nothing." in queries["Matt 27:12"]
    assert "Jesus stood before the governor." in queries["Matt 27:12"]
    assert "Then said Pilate unto him." in queries["Matt 27:12"]
    # First verse has only next context, not previous
    assert "He answered nothing." in queries["Matt 27:11"]


def test_l2_normalize_produces_unit_vectors():
    mat = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = l2_normalize(mat)
    assert np.isclose(np.linalg.norm(normed[0]), 1.0)
    assert np.allclose(normed[1], [0.0, 0.0])


def test_hybrid_selection_and_lookup_ranking():
    from build_index import build_index
    from hybrid import select_conceptual_matches
    from lookup import JTCIndex
    from parse_jtc import parse_chapter_html

    sample_html = """
    <html><body><div class="body-block">
      <h1 id="title1">The Trial Before Pilate</h1>
      <p id="p1">Introductory commentary on the trial.<a class="note-ref" href="#note1"><sup>a</sup></a></p>
      <p id="p2">When accused by the chief priests and elders, Jesus remained silent before Pilate.</p>
      <p id="p3">Unrelated closing remark.</p>
      <footer><ul>
        <li data-full-marker="a"><p id="note1_p1"><a class="scripture-ref" href="/study/scriptures/nt/matt/27?lang=eng&amp;id=p11#p11">Matthew 27:11</a>.</p></li>
      </ul></footer>
    </div></body></html>
    """
    title, paragraphs = parse_chapter_html(sample_html, 34, "chapter-34")
    # Similarity matrix for 2 verses (Matt 27:11 exact on 34:p1; Matt 27:12 unindexed) vs 3 paragraphs
    sim = np.array(
        [
            [0.91, 0.80, 0.40],  # Matt 27:11 -> 34:p1 is already exact so should skip it, keep 34:p2 (0.80)
            [0.72, 0.88, 0.50],  # Matt 27:12 -> unindexed, should keep 34:p2 (0.88) then 34:p1 (0.72)
        ],
        dtype=np.float32,
    )
    conceptual = select_conceptual_matches(
        sim,
        ["Matt 27:11", "Matt 27:12"],
        ["34:p1", "34:p2", "34:p3"],
        {"Matt 27:11": {"34:p1"}},
        min_score=0.70,
        top_k_hybrid=2,
        top_k_unindexed=3,
    )
    assert [h["pid"] for h in conceptual["Matt 27:11"]] == ["34:p2"]
    assert [h["pid"] for h in conceptual["Matt 27:12"]] == ["34:p2", "34:p1"]

    idx_data = build_index(
        {34: {"slug": "chapter-34", "title": title}},
        paragraphs,
        conceptual_matches=conceptual,
        hybrid_meta={"embedding_model": "gemini-embedding-001", "embedding_dim": 768, "min_score": 0.70},
    )
    assert idx_data["meta"]["phase"] == 2
    idx = JTCIndex(idx_data)

    # Adjacent body paragraphs 34:p1 (exact) + 34:p2 (conceptual) merge into one p1–p2 hybrid range
    res_11 = idx.search("Matt 27:11")
    assert len(res_11["results"]) == 1
    assert res_11["results"][0].pid == "34:p1"
    assert res_11["results"][0].paragraph_range == "p1–p2"
    assert res_11["results"][0].url.endswith("chapter-34?lang=eng&id=p1-p2#p1")
    assert res_11["results"][0].merged_match_types == ["exact", "conceptual"]

    # Conceptual filter returns only 34:p2 (unmerged)
    res_11_c = idx.search("Matt 27:11", match_type="conceptual")
    assert [r.pid for r in res_11_c["results"]] == ["34:p2"]
    assert res_11_c["results"][0].paragraph_range == "p2"

    # Unindexed verse Matt 27:12 merges 34:p1 + 34:p2 into p1–p2, keeping highest-ranked 34:p2 (0.88) as primary
    res_12 = idx.search("Matt 27:12")
    assert not res_12["abstained"]
    assert len(res_12["results"]) == 1
    assert res_12["results"][0].pid == "34:p2"
    assert res_12["results"][0].paragraph_range == "p1–p2"
    assert res_12["results"][0].score == 0.88

