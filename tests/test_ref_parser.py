"""Unit tests for src/ref_parser.py."""

import pytest

from ref_parser import (
    GOSPEL_VERSE_COUNTS,
    extract_citations_from_text,
    parse_scripture_href,
    parse_user_query,
)


def test_total_kjv_gospel_verse_count():
    total = sum(sum(chs) for chs in GOSPEL_VERSE_COUNTS.values())
    assert sum(GOSPEL_VERSE_COUNTS["Matt"]) == 1071
    assert sum(GOSPEL_VERSE_COUNTS["Mark"]) == 678
    assert sum(GOSPEL_VERSE_COUNTS["Luke"]) == 1151
    assert sum(GOSPEL_VERSE_COUNTS["John"]) == 879
    assert total == 3779


def test_single_and_range_references():
    cits = extract_citations_from_text("See Matt. 5:3–12 and John 3:16.")
    assert len(cits) == 2
    assert cits[0].book == "Matt"
    assert cits[0].verses == tuple(f"Matt 5:{v}" for v in range(3, 13))
    assert cits[0].span_size == 10
    assert cits[1].verses == ("John 3:16",)
    assert cits[1].span_size == 1


def test_comma_lists_and_semicolons():
    cits = extract_citations_from_text("Luke 2:1, 4–7, 11; 3:21–22")
    assert len(cits) == 1
    assert cits[0].verses == (
        "Luke 2:1",
        "Luke 2:4",
        "Luke 2:5",
        "Luke 2:6",
        "Luke 2:7",
        "Luke 2:11",
        "Luke 3:21",
        "Luke 3:22",
    )


def test_cross_chapter_verse_range():
    cits = extract_citations_from_text("Matt. 26:74–27:2")
    assert len(cits) == 1
    assert cits[0].verses == ("Matt 26:74", "Matt 26:75", "Matt 27:1", "Matt 27:2")


def test_chapter_only_and_chapter_range():
    cits = extract_citations_from_text("Read Matt. 5–7 and Luke 15.")
    assert len(cits) == 2
    assert cits[0].is_chapter_only
    assert cits[0].chapters == ("Matt 5", "Matt 6", "Matt 7")
    assert cits[1].chapters == ("Luke 15",)


def test_distinguishes_epistles_of_john_from_gospel_of_john():
    text = (
        "Compare 1 John 4:8, 2 John 1:6, 3 John 1:4, "
        "I John 3:2, II John 1:3, III John 1:2, First John 1:7, "
        "and the Gospel of John 1:1."
    )
    cits = extract_citations_from_text(text)
    keys = [(c.book, c.verses) for c in cits]
    assert ("1 Jn", ("1 Jn 4:8",)) in keys
    assert ("2 Jn", ("2 Jn 1:6",)) in keys
    assert ("3 Jn", ("3 Jn 1:4",)) in keys
    assert ("1 Jn", ("1 Jn 3:2",)) in keys
    assert ("2 Jn", ("2 Jn 1:3",)) in keys
    assert ("3 Jn", ("3 Jn 1:2",)) in keys
    assert ("1 Jn", ("1 Jn 1:7",)) in keys
    assert ("John", ("John 1:1",)) in keys
    # Gospel of John must NOT absorb any epistle verses
    john_only = [c for c in cits if c.book == "John"]
    assert len(john_only) == 1
    assert john_only[0].verses == ("John 1:1",)


def test_full_new_testament_books_and_single_chapter_shorthand():
    from ref_parser import NT_VERSE_COUNTS

    assert len(NT_VERSE_COUNTS) == 27
    assert sum(sum(chs) for chs in NT_VERSE_COUNTS.values()) == 7957

    cits = extract_citations_from_text(
        "Read Acts 2:38; Romans 8:28; 1 Cor. 15:20–22, 2 Cor. 5:17; "
        "Eph. 2:8–9; Philip. 4:13; Heb. 11:1; James 1:5; 1 Pet. 3:18–20; "
        "Jude 14; Philem. 10–12; Rev. 21:4."
    )
    by_book = {c.book: c.verses for c in cits}
    assert by_book["Acts"] == ("Acts 2:38",)
    assert by_book["Rom"] == ("Rom 8:28",)
    assert by_book["1 Cor"] == ("1 Cor 15:20", "1 Cor 15:21", "1 Cor 15:22")
    assert by_book["2 Cor"] == ("2 Cor 5:17",)
    assert by_book["Eph"] == ("Eph 2:8", "Eph 2:9")
    assert by_book["Philip"] == ("Philip 4:13",)
    assert by_book["Heb"] == ("Heb 11:1",)
    assert by_book["James"] == ("James 1:5",)
    assert by_book["1 Pet"] == ("1 Pet 3:18", "1 Pet 3:19", "1 Pet 3:20")
    assert by_book["Jude"] == ("Jude 1:14",)
    assert by_book["Philem"] == ("Philem 1:10", "Philem 1:11", "Philem 1:12")
    assert by_book["Rev"] == ("Rev 21:4",)

    assert parse_user_query("Jude")[0].chapters == ("Jude 1",)
    assert parse_user_query("Philemon")[0].chapters == ("Philem 1",)


def test_blocks_lowercase_prose_verb_mark():
    text = "Let us mark 3 important points and read Mark 4:39."
    cits = extract_citations_from_text(text, case_sensitive_book=True)
    assert len(cits) == 1
    assert cits[0].verses == ("Mark 4:39",)


def test_blocks_invalid_chapter_or_verse_bounds():
    # Matthew has 28 chapters; John 3 has 36 verses
    assert extract_citations_from_text("Matt. 29:1") == []
    assert extract_citations_from_text("John 3:99") == []
    assert extract_citations_from_text("Luke 1915") == []


def test_parse_scripture_href_variants():
    c1 = parse_scripture_href(
        "/study/scriptures/nt/matt/5?lang=eng&id=p3-p5#p3", "Matthew 5:3–5"
    )
    assert c1 is not None
    assert c1.verses == ("Matt 5:3", "Matt 5:4", "Matt 5:5")
    assert c1.source == "href"

    c2 = parse_scripture_href(
        "/study/scriptures/nt/luke/2?lang=eng&id=p1%2Cp4-p6%2Cp11#p1",
        "Luke 2:1, 4–6, 11",
    )
    assert c2 is not None
    assert c2.verses == ("Luke 2:1", "Luke 2:4", "Luke 2:5", "Luke 2:6", "Luke 2:11")

    c3 = parse_scripture_href(
        "/study/scriptures/nt/matt/5?lang=eng", "Matthew 5–7"
    )
    assert c3 is not None
    assert c3.chapters == ("Matt 5", "Matt 6", "Matt 7")

    # Full NT epistle links now resolve cleanly
    c4 = parse_scripture_href("/study/scriptures/nt/1-jn/4?lang=eng&id=p8#p8", "1 John 4:8")
    assert c4 is not None
    assert c4.book == "1 Jn"
    assert c4.verses == ("1 Jn 4:8",)

    # Out-of-scope volumes (OT, non-3Ne BoM, D&C) must still return None
    assert (
        parse_scripture_href("/study/scriptures/ot/ex/33?lang=eng&id=p11#p11", "Exodus 33:11")
        is None
    )
    assert (
        parse_scripture_href("/study/scriptures/bofm/alma/32?lang=eng&id=p21#p21", "Alma 32:21")
        is None
    )


def test_user_query_case_insensitive_and_share_snippet():
    cits = parse_user_query("jn 3:16")
    assert cits[0].verses == ("John 3:16",)

    share_text = (
        "Matthew 5:3–5\n"
        "3 Blessed are the poor in spirit...\n"
        "https://www.churchofjesuschrist.org/study/scriptures/nt/matt/5?lang=eng&id=p3-p5#p3"
    )
    cits2 = parse_user_query(share_text)
    assert len(cits2) == 1
    assert cits2[0].verses == ("Matt 5:3", "Matt 5:4", "Matt 5:5")


def test_joseph_smith_matthew_variants():
    text = "Compare Joseph Smith—Matthew 1:27 and JS-M 1:31, 36 with Matt. 24:3."
    cits = extract_citations_from_text(text)
    assert len(cits) == 3
    assert cits[0].book == "JS-M"
    assert cits[0].verses == ("JS-M 1:27",)
    assert cits[1].book == "JS-M"
    assert cits[1].verses == ("JS-M 1:31", "JS-M 1:36")
    assert cits[2].book == "Matt"
    assert cits[2].verses == ("Matt 24:3",)

    # Double-hyphen with spaces, bare book query, and href
    assert parse_user_query("Joseph Smith -- Matthew 1:27")[0].verses == ("JS-M 1:27",)
    assert parse_user_query("Joseph Smith -- Matthew")[0].chapters == ("JS-M 1",)
    assert parse_user_query("jsm")[0].chapters == ("JS-M 1",)
    assert parse_user_query("JS-M 1:99") == []
    assert parse_user_query("JS-M 2:1") == []

    href_cit = parse_scripture_href(
        "/study/scriptures/pgp/js-m/1?lang=eng&id=p31%2Cp36#p31",
        "Joseph Smith—Matthew 1:31, 36",
    )
    assert href_cit is not None
    assert href_cit.book == "JS-M"
    assert href_cit.verses == ("JS-M 1:31", "JS-M 1:36")


def test_comma_separated_chapter_colon_verse():
    cits = extract_citations_from_text("Mark 6:5; 7:33, 8:23")
    assert len(cits) == 1
    assert cits[0].verses == ("Mark 6:5", "Mark 7:33", "Mark 8:23")


def test_third_nephi_11_to_30():
    cits = parse_user_query("3 Nephi 12:48")
    assert len(cits) == 1
    assert cits[0].book == "3 Ne"
    assert cits[0].verses == ("3 Ne 12:48",)

    cits_range = extract_citations_from_text("3 Ne. 11:7; 12:1–3; 28:1–2; 30:2")
    assert len(cits_range) == 1
    assert cits_range[0].verses == (
        "3 Ne 11:7",
        "3 Ne 12:1",
        "3 Ne 12:2",
        "3 Ne 12:3",
        "3 Ne 28:1",
        "3 Ne 28:2",
        "3 Ne 30:2",
    )

    cits_href = parse_scripture_href(
        "/study/scriptures/bofm/3-ne/13?lang=eng&id=p1-p18#p1", "3 Nephi 13:1–18"
    )
    assert cits_href is not None
    assert cits_href.book == "3 Ne"
    assert len(cits_href.verses) == 18

    cits_ch_list = parse_scripture_href(
        "/study/scriptures/bofm/3-ne/26?lang=eng", "3 Nephi 26, 27"
    )
    assert cits_ch_list is not None
    assert cits_ch_list.chapters == ("3 Ne 26", "3 Ne 27")

    # Invalid verse (3 Nephi 11 only has 41 verses) and chapters outside 11-30 must be rejected
    assert parse_user_query("3 Nephi 11:48") == []
    assert parse_user_query("3 Nephi 10:1") == []
    assert parse_user_query("3 Nephi 1:1") == []
    assert parse_user_query("1 Nephi 3:7") == []
    assert (
        parse_scripture_href("/study/scriptures/bofm/3-ne/1?lang=eng&id=p13#p13", "3 Nephi 1:13")
        is None
    )


