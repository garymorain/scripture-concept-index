"""Unit tests for Scripture Helps: New Testament adapter (src/adapters/shnt.py)."""

from adapters.shnt import SHNT_CONFIG, discover_shnt_toc, parse_shnt_page_html

SAMPLE_TOC_HTML = """
<html><body>
  <a href="/study/manual/scripture-helps-new-testament/0001-title-page?lang=eng">Title Page</a>
  <a href="/study/manual/scripture-helps-new-testament/00-intro/005-important-new-testament-terms?lang=eng">Important New Testament Terms</a>
  <a href="/study/manual/scripture-helps-new-testament/08-matthew-5-luke-6?lang=eng">Matthew 5; Luke 6</a>
  <a href="/study/manual/scripture-helps-new-testament/28-acts-1-5?lang=eng">Acts 1–5</a>
</body></html>
"""

SAMPLE_MODERN_PAGE_HTML = """
<html><body>
<div class="body-block">
  <header><h1 id="title1">Acts 1–5</h1></header>
  <figure><p id="p_e4P3b">Note: External source disclaimer inside figure.</p></figure>
  <section>
    <h2 id="title2">Background and Context</h2>
    <section>
      <p class="scripture-title" id="p_j38Jv"><a class="scripture-ref" href="/study/scriptures/nt/acts/1?lang=eng&amp;id=p3#p3">Acts 1:3</a></p>
      <h3 id="p_xR7TQ">What is the passion of Christ?</h3>
      <p class="subtitle" id="subtitle1">(Compare to <a class="scripture-ref" href="/study/scriptures/nt/luke/24?lang=eng&amp;id=p39#p39">Luke 24:39</a>.)</p>
      <p id="p_j08mK">The word passion refers to the Savior’s suffering.<a class="note-ref" href="#note1"><sup>1</sup></a></p>
      <p id="p_follow">Second paragraph explaining the Resurrection.</p>
    </section>
  </section>
  <section>
    <h2 id="title16">Learn More</h2>
    <p id="p_lm1">Reading list link that should be skipped.</p>
  </section>
  <section>
    <h2 id="title20">Media</h2>
    <p id="p_vid1">Video link that should be skipped.</p>
  </section>
  <footer>
    <ol>
      <li data-full-marker="1."><p id="p_fn1">See <a class="scripture-ref" href="/study/scriptures/nt/acts/1?lang=eng&amp;id=p8#p8">Acts 1:8</a>.</p></li>
    </ol>
  </footer>
</div>
</body></html>
"""

SAMPLE_GLOSSARY_HTML = """
<html><body>
<div class="body-block">
  <header><h1 id="title1">Important New Testament Terms</h1></header>
  <p id="p9"><strong>Sanhedrin.</strong> This Greek term means assembly or council.</p>
</div>
</body></html>
"""


def test_discover_shnt_toc_skips_title_page_and_marks_intros():
    entries = discover_shnt_toc(SAMPLE_TOC_HTML)
    assert len(entries) == 3
    assert entries[0]["unit_id"] == "intro-1"
    assert entries[0]["is_intro"] is True
    assert entries[0]["label"] == "Overview"
    assert entries[1]["slug"] == "08-matthew-5-luke-6"
    assert entries[1]["label"] == "Scripture Helps"
    assert entries[2]["slug"] == "28-acts-1-5"


def test_parse_shnt_modern_hash_ids_footnotes_and_copyright():
    unit, paras = parse_shnt_page_html(
        SAMPLE_MODERN_PAGE_HTML,
        "28",
        "28-acts-1-5",
        order=28,
        unit_label="Scripture Helps",
    )
    assert unit.source_id == "shnt"
    assert unit.title == "Acts 1–5"
    assert unit.scripture_scope == ["Acts 1", "Acts 2", "Acts 3", "Acts 4", "Acts 5"]

    # Skips figure, Learn More, Media, and footer footnote paragraphs!
    assert [p.paragraph_id for p in paras] == ["p_j08mK", "p_follow"]
    assert [p.pid for p in paras] == ["shnt:28:p_j08mK", "shnt:28:p_follow"]

    # Copyright guardrail: snippet MUST be empty
    assert SHNT_CONFIG.redistributable_text is False
    assert all(p.snippet == "" for p in paras)

    # Combined heading: scripture-title + Q&A h3
    p0 = paras[0]
    assert p0.heading == "Acts 1:3 · What is the passion of Christ?"
    assert p0.section == "commentary"
    cits_by_origin = {(o.origin, k) for o in p0.citations for k in o.citation.keys}
    assert ("heading_scope", "Acts 1:3") in cits_by_origin
    assert ("heading_scope", "Luke 24:39") in cits_by_origin
    assert ("footnote", "Acts 1:8") in cits_by_origin
    assert ("unit_scope", "Acts 1") in cits_by_origin

    # Second paragraph keeps heading metadata without repeating heading_scope
    p1 = paras[1]
    assert p1.heading == "Acts 1:3 · What is the passion of Christ?"
    assert not any(o.origin == "heading_scope" for o in p1.citations)


def test_parse_shnt_glossary_extracts_bold_term():
    unit, paras = parse_shnt_page_html(
        SAMPLE_GLOSSARY_HTML,
        "intro-5",
        "00-intro/005-important-new-testament-terms",
        order=5,
        unit_label="Overview",
        is_intro=True,
    )
    assert len(paras) == 1
    assert paras[0].section == "intro"
    assert paras[0].heading == "Sanhedrin"
    assert paras[0].snippet == ""
