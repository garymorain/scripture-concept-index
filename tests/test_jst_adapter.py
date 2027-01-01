"""Unit tests for the Joseph Smith Translation Appendix adapter (src/adapters/jst.py)."""

from adapters.jst import JST_CONFIG, discover_jst_toc, parse_jst_page_html

SAMPLE_TOC_HTML = """
<html><body>
  <a href="/study/scriptures/jst/introduction?lang=eng">Introduction</a>
  <a href="/study/scriptures/jst/jst-matt?lang=eng">Contents</a>
  <a href="/study/scriptures/jst/jst-matt/5?lang=eng">JST, Matthew 5 Whoso keeps the commandments.</a>
  <a href="/study/scriptures/jst/jst-john/1?lang=eng">JST, John 1 The gospel of Jesus Christ.</a>
</body></html>
"""

SAMPLE_OFFSET_AND_ALIGNED_HTML = """
<html><body>
<div class="body-block">
  <section>
    <h2 id="title1"><strong>JST, Matthew 5:21.</strong> Compare <a class="scripture-ref" href="/study/scriptures/nt/matt/5?lang=eng&amp;id=p19#p19">Matthew 5:19</a></h2>
    <p class="study-intro" id="study_intro1">Whoso keeps the commandments and teaches others will be saved.</p>
    <p class="verse" id="p21"><span class="verse-number">21 </span>Whosoever, therefore, shall break one of these least commandments.</p>
  </section>
  <section>
    <h2 id="title2"><strong>JST, Matthew 5:27–28.</strong> Compare <a class="scripture-ref" href="/study/scriptures/nt/matt/5?lang=eng&amp;id=p25-p26#p25">Matthew 5:25–26</a></h2>
    <p class="verse" id="p27"><span class="verse-number">27 </span>Agree with thine adversary quickly.</p>
    <p class="verse" id="p28"><span class="verse-number">28 </span>Verily I say unto thee.</p>
  </section>
  <section>
    <h2 id="title3"><strong>JST, Matthew 5:30–32.</strong> Compare <a class="scripture-ref" href="/study/scriptures/nt/matt/5?lang=eng&amp;id=p28#p28">Matthew 5:28</a></h2>
    <p class="verse" id="p30"><span class="verse-number">30 </span>First expanded verse.</p>
    <p class="verse" id="p31"><span class="verse-number">31 </span>Second expanded verse.</p>
    <p class="verse" id="p32"><span class="verse-number">32 </span>Third expanded verse.</p>
  </section>
</div>
</body></html>
"""


def test_discover_jst_toc_skips_intro_and_contents_folders():
    entries = discover_jst_toc(SAMPLE_TOC_HTML)
    assert len(entries) == 2
    assert entries[0]["unit_id"] == "matt-5"
    assert entries[0]["slug"] == "jst-matt/5"
    assert entries[0]["title"] == "Matthew 5"
    assert entries[1]["unit_id"] == "john-1"
    assert entries[1]["title"] == "John 1"


def test_parse_jst_1to1_alignment_offset_and_copyright():
    unit, paras = parse_jst_page_html(
        SAMPLE_OFFSET_AND_ALIGNED_HTML,
        "matt-5",
        "jst-matt/5",
        order=35,
        fallback_title="Matthew 5",
    )
    assert unit.source_id == "jst"
    assert unit.title == "Matthew 5"
    assert [p.pid for p in paras] == [
        "jst:matt-5:p21",
        "jst:matt-5:p27",
        "jst:matt-5:p28",
        "jst:matt-5:p30",
        "jst:matt-5:p31",
        "jst:matt-5:p32",
    ]

    # Strict copyright guardrail: snippet is ALWAYS empty
    assert JST_CONFIG.redistributable_text is False
    assert all(p.snippet == "" for p in paras)

    # Offset 1-to-1: JST Matt 5:21 -> KJV Matt 5:19 (NOT Matt 5:21!)
    assert paras[0].citations[0].citation.verses == ("Matt 5:19",)
    assert "Summary: Whoso keeps the commandments" in paras[0].text

    # Aligned 2-to-2 range: p27 -> Matt 5:25, p28 -> Matt 5:26
    assert paras[1].citations[0].citation.verses == ("Matt 5:25",)
    assert paras[2].citations[0].citation.verses == ("Matt 5:26",)

    # Divergent 3-to-1 expansion: opening verse p30 receives Matt 5:28; p31/p32 do not duplicate
    assert paras[3].citations[0].citation.verses == ("Matt 5:28",)
    assert paras[4].citations == []
    assert paras[5].citations == []
