"""Unit tests for the New Testament Student Manual adapter (src/adapters/ntsm.py)."""

from adapters.ntsm import NTSM_CONFIG, discover_ntsm_toc, parse_ntsm_chapter_html

SAMPLE_TOC_HTML = """
<html><body>
  <a href="/study/manual/new-testament-student-manual/title-page?lang=eng">Title Page</a>
  <a href="/study/manual/new-testament-student-manual/introduction?lang=eng">Introduction</a>
  <a href="/study/manual/new-testament-student-manual/chapter-1?lang=eng">Chapter 1: Introduction to the New Testament</a>
  <a href="/study/manual/new-testament-student-manual/introduction-to-matthew/chapter-3?lang=eng">Chapter 3: Matthew 5–7</a>
  <a href="/study/manual/new-testament-student-manual/acts/chapter-29-acts-1-2?lang=eng">Chapter 29: Acts 1–2</a>
</body></html>
"""

SAMPLE_NTSM_CHAPTER_HTML = """
<html><body>
<div class="body-block">
  <header>
    <p id="title_number1">29</p>
    <h1 id="title1">Acts 1–2</h1>
  </header>
  <section>
    <h2 id="figure1_title1">Introduction to the Acts of the Apostles</h2>
    <h3 id="figure1_p19"><a class="scripture-ref" href="/study/scriptures/nt/acts/21?lang=eng">Acts 21–28</a></h3>
    <p id="figure1_p20">Book overview inside figure box that should not pollute chapter 29.</p>
  </section>
  <section>
    <h2 id="title2">Introduction and Timeline for Acts 1–2</h2>
    <p id="p1">Opening introduction paragraph for Acts 1–2.</p>
  </section>
  <section>
    <h2 id="title3">Commentary for Acts 1–2</h2>
    <section>
      <h3 id="title4"><a class="scripture-ref" href="/study/scriptures/nt/acts/2?lang=eng&amp;id=p38#p38">Acts 2:38</a>. “Repent, and Be Baptized”</h3>
      <aside><p id="figure2_p1">Video callout box that must be skipped.</p></aside>
      <p id="p2">First paragraph explaining repentance and baptism by authority.</p>
      <blockquote>
        <p id="p3">Prophetic quote reinforcing <a class="scripture-ref" href="/study/scriptures/nt/john/3?lang=eng&amp;id=p5#p5">John 3:5</a>.</p>
      </blockquote>
    </section>
  </section>
  <section>
    <h2 id="title5">Points to Ponder</h2>
    <p id="p4">How can you apply <a class="scripture-ref" href="/study/scriptures/nt/acts/2?lang=eng&amp;id=p38#p38">Acts 2:38</a> today?</p>
  </section>
</div>
</body></html>
"""


def test_discover_ntsm_toc_preserves_multi_segment_slugs():
    entries = discover_ntsm_toc(SAMPLE_TOC_HTML)
    assert [e["unit_id"] for e in entries] == ["1", "3", "29"]
    assert entries[0]["slug"] == "chapter-1"
    assert entries[1]["slug"] == "introduction-to-matthew/chapter-3"
    assert entries[1]["title"] == "Matthew 5–7"
    assert entries[2]["slug"] == "acts/chapter-29-acts-1-2"


def test_parse_ntsm_chapter_heading_scope_copyright_and_figure_filtering():
    unit, paras = parse_ntsm_chapter_html(
        SAMPLE_NTSM_CHAPTER_HTML,
        "29",
        "acts/chapter-29-acts-1-2",
        order=29,
    )
    assert unit.source_id == "ntsm"
    assert unit.label == "Chapter 29"
    assert unit.title == "Acts 1–2"
    assert unit.scripture_scope == ["Acts 1", "Acts 2"]

    # Must skip figure1_p20 and figure2_p1, keeping only p1..p4
    assert [p.paragraph_id for p in paras] == ["p1", "p2", "p3", "p4"]
    assert [p.pid for p in paras] == ["ntsm:29:p1", "ntsm:29:p2", "ntsm:29:p3", "ntsm:29:p4"]

    # Strict copyright guardrail: snippet MUST be empty for every NTSM paragraph
    assert NTSM_CONFIG.redistributable_text is False
    assert all(p.snippet == "" for p in paras)

    # p1: intro section with unit_scope fallback (Acts 1, Acts 2) and NO pollution from figure1_p19 (Acts 21-28)
    assert paras[0].section == "intro"
    p1_keys = [k for o in paras[0].citations for k in o.citation.keys]
    assert "Acts 1" in p1_keys and "Acts 2" in p1_keys
    assert "Acts 21" not in p1_keys

    # p2: opening paragraph of commentary block receives heading_scope citation (Acts 2:38)
    assert paras[1].section == "commentary"
    assert paras[1].heading == "Acts 2:38. “Repent, and Be Baptized”"
    assert any(o.origin == "heading_scope" and "Acts 2:38" in o.citation.verses for o in paras[1].citations)

    # p3: blockquote paragraph under same heading retains heading metadata, gets inline John 3:5,
    # and does NOT duplicate heading_scope (opening-paragraph attachment rule)
    assert paras[2].section == "commentary"
    assert paras[2].heading == "Acts 2:38. “Repent, and Be Baptized”"
    assert not any(o.origin == "heading_scope" for o in paras[2].citations)
    assert any(o.origin == "inline" and "John 3:5" in o.citation.verses for o in paras[2].citations)

    # p4: Points to Ponder classified as study_helps
    assert paras[3].section == "study_helps"
    assert paras[3].url == (
        "https://www.churchofjesuschrist.org/study/manual/new-testament-student-manual/"
        "acts/chapter-29-acts-1-2?lang=eng&id=p4#p4"
    )
