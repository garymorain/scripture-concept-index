"""Unit tests for src/parse_jtc.py and src/build_index.py."""

from parse_jtc import parse_chapter_html
from build_index import build_index

SAMPLE_HTML = """
<html><body>
<div class="body-block">
  <h1 id="title1">The Sermon on the Mount</h1>
  <section>
    <p id="p1">Introductory paragraph discussing the sermon.</p>
    <h2 id="title2">The Beatitudes<a class="note-ref" href="#note1"><sup data-value="a"></sup></a></h2>
    <p id="p2">Blessed are the poor in spirit.<a class="note-ref" href="#note2"><sup data-value="b"></sup></a></p>
  </section>
  <section>
    <h2 id="title3">Notes to Chapter 17</h2>
    <ol>
      <li><p id="p3"><strong>Poor in Spirit.</strong>—See <a class="scripture-ref" href="/study/scriptures/nt/matt/5?lang=eng&amp;id=p3#p3">Matthew 5:3</a>.</p></li>
    </ol>
  </section>
  <footer>
    <ul>
      <li data-full-marker="a"><p id="note1_p1"><a class="scripture-ref" href="/study/scriptures/nt/matt/5?lang=eng&amp;id=p3-p12#p3">Matthew 5:3–12</a>; compare <a class="scripture-ref" href="/study/scriptures/nt/luke/6?lang=eng&amp;id=p20-p26#p20">Luke 6:20–26</a>.</p></li>
      <li data-full-marker="b"><p id="note2_p1"><a class="scripture-ref" href="/study/scriptures/nt/matt/5?lang=eng&amp;id=p3#p3">Matthew 5:3</a>.</p></li>
    </ul>
  </footer>
</div>
</body></html>
"""


def test_parse_chapter_resolves_heading_body_and_notes():
    title, paragraphs = parse_chapter_html(SAMPLE_HTML, 17, "chapter-17")
    assert title == "The Sermon on the Mount"
    assert [p.paragraph_id for p in paragraphs] == ["p1", "p2", "p3"]

    p2 = paragraphs[1]
    assert p2.section == "body"
    assert p2.heading == "The Beatitudes"
    assert p2.text == "Blessed are the poor in spirit."
    origins = {occ.origin for occ in p2.citations}
    assert "heading_note" in origins
    assert "footnote" in origins

    p3 = paragraphs[2]
    assert p3.section == "notes"
    assert p3.heading == "Notes to Chapter 17: Poor in Spirit"


def test_build_index_deduplicates_and_ranks_specificity():
    title, paragraphs = parse_chapter_html(SAMPLE_HTML, 17, "chapter-17")
    idx = build_index({17: {"slug": "chapter-17", "title": title}}, paragraphs)

    # Matt 5:3 appears in p2 via both heading_note (span 10) and footnote (span 1);
    # deduplication should keep the span-1 footnote on p2, AND body p2 ranks before notes p3!
    hits = idx["verses"]["Matt 5:3"]
    assert len(hits) == 2
    assert hits[0]["pid"] == "17:p2"
    assert hits[0]["span"] == 1
    assert hits[0]["origin"] == "footnote"
    assert hits[1]["pid"] == "17:p3"
    assert hits[1]["origin"] == "inline"

    # Matt 5:4 comes only from the heading_note attached to p2
    hits_5_4 = idx["verses"]["Matt 5:4"]
    assert len(hits_5_4) == 1
    assert hits_5_4[0]["pid"] == "17:p2"
    assert hits_5_4[0]["origin"] == "heading_note"
    assert hits_5_4[0]["span"] == 10
