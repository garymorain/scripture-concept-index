"""New Testament + 3 Nephi 11–30 + Joseph Smith—Matthew reference parser, normalizer, and expander.

Handles:
1. Structured churchofjesuschrist.org scripture hrefs
   (e.g. /study/scriptures/nt/matt/5?lang=eng&id=p3-p12#p3,
         /study/scriptures/nt/rom/8?lang=eng&id=p28#p28,
         /study/scriptures/bofm/3-ne/12?lang=eng&id=p48#p48)
2. Free-text scripture citations in manual prose/headings/footnotes and user queries
   (e.g. "Matt. 5:3-12", "Luke 2:1, 4-7, 11", "John 1:1-5; 14:6",
   "1 Cor. 15:20-22", "Rev. 21:4", "Jude 1:14", "Jude 14", Gospel Library share snippets)
3. Strict KJV/LDS chapter/verse bounds validation
   (all 27 NT books = 7,957 verses; 3 Nephi 11-30 = 529; JS-M 1 = 55 -> 8,541 verses total)
4. Protection against false positives like lowercase "mark 2" or out-of-bounds chapters/verses
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import parse_qs, unquote, urlparse

# Exact KJV verse counts per chapter for the four Gospels (3,779 verses total).
GOSPEL_VERSE_COUNTS: dict[str, list[int]] = {
    "Matt": [
        25, 23, 17, 25, 48, 34, 29, 34, 38, 42,
        30, 50, 58, 36, 39, 28, 27, 35, 30, 34,
        46, 46, 39, 51, 46, 75, 66, 20,
    ],
    "Mark": [
        45, 28, 35, 41, 43, 56, 37, 38, 50, 52,
        33, 44, 37, 72, 47, 20,
    ],
    "Luke": [
        80, 52, 38, 44, 39, 49, 50, 56, 62, 42,
        54, 59, 35, 35, 32, 31, 37, 43, 48, 47,
        38, 71, 56, 53,
    ],
    "John": [
        51, 25, 36, 54, 47, 71, 53, 59, 41, 42,
        57, 50, 38, 31, 27, 33, 26, 40, 42, 31,
        25,
    ],
}

# Exact KJV verse counts for all 27 New Testament books (7,957 verses total).
NT_VERSE_COUNTS: dict[str, list[int]] = {
    **GOSPEL_VERSE_COUNTS,
    "Acts": [
        26, 47, 26, 37, 42, 15, 60, 40, 43, 48,
        30, 25, 52, 28, 41, 40, 34, 28, 41, 38,
        40, 30, 35, 27, 27, 32, 44, 31,
    ],
    "Rom": [
        32, 29, 31, 25, 21, 23, 25, 39, 33, 21,
        36, 21, 14, 23, 33, 27,
    ],
    "1 Cor": [
        31, 16, 23, 21, 13, 20, 40, 13, 27, 33,
        34, 31, 13, 40, 58, 24,
    ],
    "2 Cor": [
        24, 17, 18, 18, 21, 18, 16, 24, 15, 18,
        33, 21, 14,
    ],
    "Gal": [24, 21, 29, 31, 26, 18],
    "Eph": [23, 22, 21, 32, 33, 24],
    "Philip": [30, 30, 21, 23],
    "Col": [29, 23, 25, 18],
    "1 Thes": [10, 20, 13, 18, 28],
    "2 Thes": [12, 17, 18],
    "1 Tim": [20, 15, 16, 16, 25, 21],
    "2 Tim": [18, 26, 17, 22],
    "Titus": [16, 15, 15],
    "Philem": [25],
    "Heb": [14, 18, 19, 16, 14, 20, 28, 13, 28, 39, 40, 29, 25],
    "James": [27, 26, 18, 17, 20],
    "1 Pet": [25, 25, 22, 19, 14],
    "2 Pet": [21, 22, 18],
    "1 Jn": [10, 29, 24, 21, 21],
    "2 Jn": [13],
    "3 Jn": [14],
    "Jude": [25],
    "Rev": [
        20, 29, 22, 11, 14, 17, 17, 13, 21, 11,
        19, 17, 18, 20, 8, 21, 18, 24, 21, 15,
        27, 21,
    ],
}

# Supported scripture chapter -> verse count map
# (All 27 New Testament books + 3 Nephi 11-30 + Joseph Smith—Matthew 1 = 281 chapters, 8,541 verses).
SCRIPTURE_CHAPTER_VERSES: dict[str, dict[int, int]] = {
    **{
        book: {ch: count for ch, count in enumerate(counts, 1)}
        for book, counts in NT_VERSE_COUNTS.items()
    },
    "3 Ne": {
        11: 41,
        12: 48,
        13: 34,
        14: 27,
        15: 24,
        16: 20,
        17: 25,
        18: 39,
        19: 36,
        20: 46,
        21: 29,
        22: 17,
        23: 14,
        24: 18,
        25: 6,
        26: 21,
        27: 33,
        28: 40,
        29: 9,
        30: 2,
    },
    "JS-M": {
        1: 55,
    },
}

SINGLE_CHAPTER_BOOKS: frozenset[str] = frozenset({"Philem", "2 Jn", "3 Jn", "Jude", "JS-M"})

BOOK_FULL_NAME: dict[str, str] = {
    "Matt": "Matthew",
    "Mark": "Mark",
    "Luke": "Luke",
    "John": "John",
    "Acts": "Acts",
    "Rom": "Romans",
    "1 Cor": "1 Corinthians",
    "2 Cor": "2 Corinthians",
    "Gal": "Galatians",
    "Eph": "Ephesians",
    "Philip": "Philippians",
    "Col": "Colossians",
    "1 Thes": "1 Thessalonians",
    "2 Thes": "2 Thessalonians",
    "1 Tim": "1 Timothy",
    "2 Tim": "2 Timothy",
    "Titus": "Titus",
    "Philem": "Philemon",
    "Heb": "Hebrews",
    "James": "James",
    "1 Pet": "1 Peter",
    "2 Pet": "2 Peter",
    "1 Jn": "1 John",
    "2 Jn": "2 John",
    "3 Jn": "3 John",
    "Jude": "Jude",
    "Rev": "Revelation",
    "3 Ne": "3 Nephi",
    "JS-M": "Joseph Smith—Matthew",
}

BOOK_URL_PARTS: dict[str, tuple[str, str]] = {
    "Matt": ("nt", "matt"),
    "Mark": ("nt", "mark"),
    "Luke": ("nt", "luke"),
    "John": ("nt", "john"),
    "Acts": ("nt", "acts"),
    "Rom": ("nt", "rom"),
    "1 Cor": ("nt", "1-cor"),
    "2 Cor": ("nt", "2-cor"),
    "Gal": ("nt", "gal"),
    "Eph": ("nt", "eph"),
    "Philip": ("nt", "philip"),
    "Col": ("nt", "col"),
    "1 Thes": ("nt", "1-thes"),
    "2 Thes": ("nt", "2-thes"),
    "1 Tim": ("nt", "1-tim"),
    "2 Tim": ("nt", "2-tim"),
    "Titus": ("nt", "titus"),
    "Philem": ("nt", "philem"),
    "Heb": ("nt", "heb"),
    "James": ("nt", "james"),
    "1 Pet": ("nt", "1-pet"),
    "2 Pet": ("nt", "2-pet"),
    "1 Jn": ("nt", "1-jn"),
    "2 Jn": ("nt", "2-jn"),
    "3 Jn": ("nt", "3-jn"),
    "Jude": ("nt", "jude"),
    "Rev": ("nt", "rev"),
    "3 Ne": ("bofm", "3-ne"),
    "JS-M": ("pgp", "js-m"),
}

URL_SLUG_TO_BOOK: dict[tuple[str, str], str] = {
    v: k for k, v in BOOK_URL_PARTS.items()
}


def _numbered_aliases(ordinals: tuple[str, ...], names: tuple[str, ...], canonical: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for ord_str in ordinals:
        for nm in names:
            out[f"{ord_str} {nm}"] = canonical
            if ord_str.isdigit():
                out[f"{ord_str}{nm}"] = canonical
    return out


BOOK_ALIASES: dict[str, str] = {
    # Gospels
    "matthew": "Matt",
    "matt": "Matt",
    "mat": "Matt",
    "mt": "Matt",
    "st matthew": "Matt",
    "st. matthew": "Matt",
    "mark": "Mark",
    "mrk": "Mark",
    "mk": "Mark",
    "st mark": "Mark",
    "st. mark": "Mark",
    "luke": "Luke",
    "luk": "Luke",
    "lk": "Luke",
    "st luke": "Luke",
    "st. luke": "Luke",
    "john": "John",
    "jhn": "John",
    "jn": "John",
    "st john": "John",
    "st. john": "John",
    # Acts & Paul's Epistles
    "acts": "Acts",
    "act": "Acts",
    "acts of the apostles": "Acts",
    "romans": "Rom",
    "rom": "Rom",
    "ro": "Rom",
    "rm": "Rom",
    **_numbered_aliases(("1", "1st", "i", "first"), ("corinthians", "cor", "co"), "1 Cor"),
    **_numbered_aliases(("2", "2nd", "ii", "second"), ("corinthians", "cor", "co"), "2 Cor"),
    "galatians": "Gal",
    "gal": "Gal",
    "ga": "Gal",
    "ephesians": "Eph",
    "eph": "Eph",
    "ephes": "Eph",
    "philippians": "Philip",
    "philip": "Philip",
    "phil": "Philip",
    "php": "Philip",
    "colossians": "Col",
    "col": "Col",
    **_numbered_aliases(("1", "1st", "i", "first"), ("thessalonians", "thess", "thes", "th"), "1 Thes"),
    **_numbered_aliases(("2", "2nd", "ii", "second"), ("thessalonians", "thess", "thes", "th"), "2 Thes"),
    **_numbered_aliases(("1", "1st", "i", "first"), ("timothy", "tim", "ti"), "1 Tim"),
    **_numbered_aliases(("2", "2nd", "ii", "second"), ("timothy", "tim", "ti"), "2 Tim"),
    "titus": "Titus",
    "tit": "Titus",
    "philemon": "Philem",
    "philem": "Philem",
    "phlm": "Philem",
    "phm": "Philem",
    # General Epistles & Revelation
    "hebrews": "Heb",
    "heb": "Heb",
    "james": "James",
    "jas": "James",
    "jm": "James",
    **_numbered_aliases(("1", "1st", "i", "first"), ("peter", "pet", "pe", "pt"), "1 Pet"),
    **_numbered_aliases(("2", "2nd", "ii", "second"), ("peter", "pet", "pe", "pt"), "2 Pet"),
    **_numbered_aliases(("1", "1st", "i", "first"), ("john", "jn", "jhn"), "1 Jn"),
    **_numbered_aliases(("2", "2nd", "ii", "second"), ("john", "jn", "jhn"), "2 Jn"),
    **_numbered_aliases(("3", "3rd", "iii", "third"), ("john", "jn", "jhn"), "3 Jn"),
    "jude": "Jude",
    "jud": "Jude",
    "revelation": "Rev",
    "revelations": "Rev",
    "rev": "Rev",
    "re": "Rev",
    # Restoration ministry parallels
    **_numbered_aliases(("3", "3rd", "iii", "third"), ("nephi", "ne"), "3 Ne"),
    "joseph smith matthew": "JS-M",
    "joseph smith matt": "JS-M",
    "js-m": "JS-M",
    "js m": "JS-M",
    "j s m": "JS-M",
    "jsm": "JS-M",
    "js-matt": "JS-M",
    "js matt": "JS-M",
    "js-matthew": "JS-M",
    "js matthew": "JS-M",
}

DASH_CHARS = r"[\-\u2010\u2011\u2012\u2013\u2014\u2212]"

_JSM_BOOK_PATTERN = (
    rf"(?:Joseph\s+Smith(?:\s*{DASH_CHARS}+\s*|\s+)(?:Matthew|Matt\.?)"
    rf"|J\.?S\.?(?:\s*{DASH_CHARS}+\s*|\s+)(?:Matthew|Matt\.?|M\.?)|JSM\.?)"
)

_ORD_12 = r"(?:1|2|1st|2nd|I|II|First|Second)"
_ORD_123 = r"(?:1|2|3|1st|2nd|3rd|I|II|III|First|Second|Third)"

# Order matters: multi-word/numbered books MUST precede bare book names (e.g., "1 John" before "John",
# "Philemon" before "Philip", "Joseph Smith—Matthew" before "Matthew").
_BOOK_PATTERN = (
    rf"(?:{_JSM_BOOK_PATTERN}"
    r"|(?:3|3rd|III|Third)\s+(?:Nephi|Ne\.?)|3Ne\.?"
    rf"|{_ORD_123}\s+(?:John|Jhn\.?|Jn\.?)|[123](?:John|Jhn\.?|Jn\.?)"
    rf"|{_ORD_12}\s+(?:Corinthians|Cor\.?)|[12]Cor\.?"
    rf"|{_ORD_12}\s+(?:Thessalonians|Thess\.?|Thes\.?)|[12](?:Thess\.?|Thes\.?)"
    rf"|{_ORD_12}\s+(?:Timothy|Tim\.?)|[12]Tim\.?"
    rf"|{_ORD_12}\s+(?:Peter|Pet\.?)|[12]Pet\.?"
    r"|(?:St\.?\s+)?(?:Matthew|Matt\.?|Mat\.?|Mt\.?|Mark|Mrk\.?|Mk\.?|Luke|Luk\.?|Lk\.?|John|Jhn\.?|Jn\.?)"
    r"|Acts(?:\s+of\s+the\s+Apostles)?"
    r"|Romans|Rom\.?"
    r"|Galatians|Gal\.?"
    r"|Ephesians|Ephes\.?|Eph\.?"
    r"|Philemon|Philem\.?|Phlm\.?|Phm\.?"
    r"|Philippians|Philip\.?|Phil\.?|Php\.?"
    r"|Colossians|Col\.?"
    r"|Titus|Tit\.?"
    r"|Hebrews|Heb\.?"
    r"|James|Jas\.?"
    r"|Jude"
    r"|Revelations?|Rev\.?)"
)

_BARE_SINGLE_CHAPTER_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<book>{_JSM_BOOK_PATTERN}"
    r"|Philemon|Philem\.?"
    r"|Jude"
    r"|(?:2|2nd|II|Second|3|3rd|III|Third)\s+(?:John|Jhn\.?|Jn\.?)"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# After a book name, capture the chapter/verse spec sequence (may include semicolons for same book,
# e.g., "Matt. 5:3–12; 6:9–13" or "Luke 2:1, 4–7, 11").
# Negative lookahead prevents swallowing the ordinal of a following numbered book (e.g., "1 John 4:8, 2 John 1:6").
_NEXT_NUM_BOOK_LOOKAHEAD = r"(?!\s+(?:John|Jhn\.?|Jn\.?|Corinthians|Cor\.?|Thessalonians|Thess\.?|Thes\.?|Timothy|Tim\.?|Peter|Pet\.?|Nephi|Ne\.?)\b)"
_SPEC_UNIT = (
    rf"\d+(?:\s*:\s*\d+(?:\s*{DASH_CHARS}\s*(?:\d+\s*:\s*)?\d+)?"
    rf"(?:\s*,\s*(?:(?:\d+\s*:\s*)?\d+\s*{DASH_CHARS}\s*(?:\d+\s*:\s*)?\d+|\d+\s*:\s*\d+|\d+{_NEXT_NUM_BOOK_LOOKAHEAD}))*"
    rf"|\s*{DASH_CHARS}\s*\d+|{_NEXT_NUM_BOOK_LOOKAHEAD})"
)

_CITATION_RE_SENSITIVE = re.compile(
    rf"(?<![A-Za-z0-9])"
    rf"(?P<book>{_BOOK_PATTERN})\s+"
    rf"(?P<spec>{_SPEC_UNIT}(?:\s*;\s*{_SPEC_UNIT})*)",
)

_CITATION_RE_INSENSITIVE = re.compile(
    rf"(?<![A-Za-z0-9])"
    rf"(?P<book>{_BOOK_PATTERN})\s+"
    rf"(?P<spec>{_SPEC_UNIT}(?:\s*;\s*{_SPEC_UNIT})*)",
    re.IGNORECASE,
)

# Safety guards: avoid matching bare "John" / "Cor" / "Pet" / "Tim" / "Thes" after a stray ordinal,
# or bare "Matt" immediately after "Joseph Smith—"
_ORDINAL_BEFORE_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])(?:[1234]|1st|2nd|3rd|4th|I{1,3}|IV|First|Second|Third|Fourth)\s+$",
    re.IGNORECASE,
)

_JSM_BEFORE_RE = re.compile(
    rf"(?:Joseph\s+Smith|JS)\s*{DASH_CHARS}\s*$",
    re.IGNORECASE,
)

# Build dynamic URL slug regex covering all 27 NT books + 3 Nephi + JS-M
_NT_SLUGS = "|".join(
    re.escape(slug) for vol, slug in BOOK_URL_PARTS.values() if vol == "nt"
)
_SCRIPTURE_URL_RE = re.compile(
    rf"(?:https?://(?:www\.)?churchofjesuschrist\.org)?/study/scriptures/(?:nt/(?:{_NT_SLUGS})|bofm/3-ne|pgp/js-m)/\d+(?:\?[^\s\"'<>)]*)?(?:#[^\s\"'<>)]*)?",
    re.IGNORECASE,
)
_SCRIPTURE_HREF_PATH_RE = re.compile(
    rf"/study/scriptures/(nt|bofm|pgp)/({_NT_SLUGS}|3-ne|js-m)/(\d+)$",
    re.IGNORECASE,
)

# Regex verifying a verse key belongs to one of the supported canonical books
_CANONICAL_BOOKS_ALT = "|".join(re.escape(b) for b in SCRIPTURE_CHAPTER_VERSES.keys())
CANONICAL_VERSE_KEY_RE = re.compile(rf"^({_CANONICAL_BOOKS_ALT}) (\d+):(\d+)$")
CANONICAL_CHAPTER_KEY_RE = re.compile(rf"^({_CANONICAL_BOOKS_ALT}) (\d+)$")


@dataclass(frozen=True)
class Citation:
    """A parsed and expanded scripture citation."""

    book: str  # Canonical short name: Matt, Acts, Rom, 1 Cor, 3 Ne, JS-M, etc.
    raw: str  # Original citation text
    verses: tuple[str, ...] = field(default_factory=tuple)  # e.g. ("Matt 5:3", "Matt 5:4")
    chapters: tuple[str, ...] = field(default_factory=tuple)  # e.g. ("Matt 5",) when chapter-only
    source: str = "regex"  # "href" or "regex"

    @property
    def is_chapter_only(self) -> bool:
        return len(self.verses) == 0 and len(self.chapters) > 0

    @property
    def span_size(self) -> int:
        """Number of verses represented (used for specificity ranking)."""
        if self.verses:
            return len(self.verses)
        total = 0
        for ch_key in self.chapters:
            parts = ch_key.rsplit(" ", 1)
            if len(parts) == 2 and parts[1].isdigit():
                total += max_verse(parts[0], int(parts[1])) or 30
        return total or 30

    @property
    def keys(self) -> tuple[str, ...]:
        """All index keys represented by this citation."""
        return self.verses if self.verses else self.chapters


def normalize_book(name: str) -> str | None:
    cleaned = re.sub(rf"\s*{DASH_CHARS}+\s*", " ", name.strip())
    cleaned = re.sub(r"\.", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    if cleaned in ("j s m", "js m", "jsm"):
        return "JS-M"
    return BOOK_ALIASES.get(cleaned)


def format_citation_label(book: str, raw: str) -> str:
    """Ensure the display citation includes the book name (footnotes often say '17:5, 24' or 'verses 23, 25')."""
    cleaned = raw.strip()
    if not cleaned:
        return BOOK_FULL_NAME.get(book, book)
    # Check if cleaned already begins with a recognizable book name
    m = re.match(rf"^(?:{_BOOK_PATTERN})(?![A-Za-z])", cleaned, re.IGNORECASE)
    if m and normalize_book(m.group(0)) is not None:
        return cleaned
    return f"{BOOK_FULL_NAME.get(book, book)} ({cleaned})"


def is_valid_chapter(book: str, chapter: int) -> bool:
    chapters = SCRIPTURE_CHAPTER_VERSES.get(book)
    return chapters is not None and chapter in chapters


def max_verse(book: str, chapter: int) -> int | None:
    chapters = SCRIPTURE_CHAPTER_VERSES.get(book)
    if chapters is None:
        return None
    return chapters.get(chapter)


def is_valid_verse(book: str, chapter: int, verse: int) -> bool:
    mv = max_verse(book, chapter)
    return mv is not None and 1 <= verse <= mv


def expand_verse_range(
    book: str,
    start_ch: int,
    start_v: int,
    end_ch: int,
    end_v: int,
) -> list[str]:
    """Expand a single- or cross-chapter verse range into canonical verse keys."""
    if not is_valid_chapter(book, start_ch) or not is_valid_chapter(book, end_ch):
        return []
    if (end_ch, end_v) < (start_ch, start_v):
        return []
    if not is_valid_verse(book, start_ch, start_v):
        return []
    end_max = max_verse(book, end_ch)
    assert end_max is not None
    if end_v > end_max:
        return []

    out: list[str] = []
    for ch in range(start_ch, end_ch + 1):
        ch_max = max_verse(book, ch)
        if ch_max is None:
            return []
        v_lo = start_v if ch == start_ch else 1
        v_hi = end_v if ch == end_ch else ch_max
        for v in range(v_lo, v_hi + 1):
            out.append(f"{book} {ch}:{v}")
    return out


def _parse_spec_segment(book: str, segment: str) -> tuple[list[str], list[str]]:
    """Parse one semicolon-delimited segment like '5:3-12, 15' or '5-7' or '5'.

    Returns (verses, chapter_only_keys).
    """
    seg = segment.strip()
    if not seg:
        return [], []

    # Check if segment contains a colon (verse-level specification)
    if ":" in seg:
        ch_str, rest = seg.split(":", 1)
        ch_str = ch_str.strip()
        if not ch_str.isdigit():
            return [], []
        current_ch = int(ch_str)
        if not is_valid_chapter(book, current_ch):
            return [], []

        verses: list[str] = []
        for item in rest.split(","):
            item = item.strip()
            if not item:
                continue
            m_ch_v_range = re.fullmatch(
                rf"(\d+)\s*:\s*(\d+)\s*{DASH_CHARS}\s*(\d+)", item
            )
            if m_ch_v_range:
                ch2, v1, v2 = int(m_ch_v_range.group(1)), int(m_ch_v_range.group(2)), int(m_ch_v_range.group(3))
                current_ch = ch2
                verses.extend(expand_verse_range(book, current_ch, v1, current_ch, v2))
                continue

            m_ch_v = re.fullmatch(r"(\d+)\s*:\s*(\d+)", item)
            if m_ch_v:
                ch2, v = int(m_ch_v.group(1)), int(m_ch_v.group(2))
                current_ch = ch2
                if is_valid_verse(book, current_ch, v):
                    verses.append(f"{book} {current_ch}:{v}")
                continue

            m_cross = re.fullmatch(
                rf"(\d+)\s*{DASH_CHARS}\s*(\d+)\s*:\s*(\d+)", item
            )
            if m_cross:
                v1, ch2, v2 = int(m_cross.group(1)), int(m_cross.group(2)), int(m_cross.group(3))
                verses.extend(expand_verse_range(book, current_ch, v1, ch2, v2))
                current_ch = ch2
                continue

            m_range = re.fullmatch(rf"(\d+)\s*{DASH_CHARS}\s*(\d+)", item)
            if m_range:
                v1, v2 = int(m_range.group(1)), int(m_range.group(2))
                verses.extend(expand_verse_range(book, current_ch, v1, current_ch, v2))
                continue

            m_single = re.fullmatch(r"(\d+)", item)
            if m_single:
                v = int(m_single.group(1))
                if is_valid_verse(book, current_ch, v):
                    verses.append(f"{book} {current_ch}:{v}")
                continue
        return verses, []

    # No colon: handle single-chapter verse shorthand like "Jude 14" or "Philem 10-12"
    if book in SINGLE_CHAPTER_BOOKS:
        m_vrange = re.fullmatch(rf"(\d+)\s*{DASH_CHARS}\s*(\d+)", seg)
        if m_vrange:
            v1, v2 = int(m_vrange.group(1)), int(m_vrange.group(2))
            if v2 > 1 and is_valid_verse(book, 1, v1) and is_valid_verse(book, 1, v2):
                return expand_verse_range(book, 1, v1, 1, v2), []
        if seg.isdigit():
            n = int(seg)
            if n == 1:
                return [], [f"{book} 1"]
            if n > 1 and is_valid_verse(book, 1, n):
                return [f"{book} 1:{n}"], []
            return [], []

    # Multi-chapter book without colon: either chapter range "5-7" or single chapter "5"
    m_ch_range = re.fullmatch(rf"(\d+)\s*{DASH_CHARS}\s*(\d+)", seg)
    if m_ch_range:
        c1, c2 = int(m_ch_range.group(1)), int(m_ch_range.group(2))
        if is_valid_chapter(book, c1) and is_valid_chapter(book, c2) and c1 <= c2:
            return [], [f"{book} {c}" for c in range(c1, c2 + 1)]
        return [], []

    if seg.isdigit():
        c = int(seg)
        if is_valid_chapter(book, c):
            return [], [f"{book} {c}"]

    return [], []


def parse_scripture_href(href: str, anchor_text: str = "") -> Citation | None:
    """Parse a churchofjesuschrist.org NT / 3 Nephi 11-30 / JS-M href into a Citation.

    Examples:
        /study/scriptures/nt/matt/5?lang=eng&id=p3-p12#p3
        /study/scriptures/nt/1-cor/15?lang=eng&id=p20-p22#p20
        /study/scriptures/nt/luke/2?lang=eng&id=p1%2Cp4-p7%2Cp11#p1
        /study/scriptures/nt/john/3?lang=eng
    """
    parsed = urlparse(href)
    path = parsed.path.rstrip("/")
    m = _SCRIPTURE_HREF_PATH_RE.search(path)
    if not m:
        return None

    book = URL_SLUG_TO_BOOK.get((m.group(1).lower(), m.group(2).lower()))
    if not book:
        return None
    chapter = int(m.group(3))
    if not is_valid_chapter(book, chapter):
        return None

    qs = parse_qs(parsed.query)
    id_param = unquote(qs.get("id", [""])[0])
    raw = " ".join(anchor_text.split()) if anchor_text else f"{book} {chapter}"

    # Check if anchor_text specifies a multi-chapter range (e.g. "Matt. 5–7", "Acts 1–2")
    # or comma chapter list (e.g. "3 Nephi 26, 27") when the href points to the starting chapter.
    if anchor_text and not id_param:
        m_ch_range = re.search(
            rf"\b{chapter}\s*{DASH_CHARS}\s*(\d+)\b(?!\s*:)", anchor_text
        )
        if m_ch_range:
            end_ch = int(m_ch_range.group(1))
            if is_valid_chapter(book, end_ch) and end_ch > chapter:
                return Citation(
                    book=book,
                    raw=raw,
                    chapters=tuple(
                        f"{book} {c}"
                        for c in range(chapter, end_ch + 1)
                        if is_valid_chapter(book, c)
                    ),
                    source="href",
                )
        m_ch_list = re.search(
            rf"\b{chapter}((?:\s*,\s*\d+)+)\b(?!\s*:)", anchor_text
        )
        if m_ch_list:
            extra = [int(x.strip()) for x in m_ch_list.group(1).split(",") if x.strip().isdigit()]
            valid_chs = [chapter] + [c for c in extra if is_valid_chapter(book, c)]
            if len(valid_chs) > 1:
                return Citation(
                    book=book,
                    raw=raw,
                    chapters=tuple(f"{book} {c}" for c in dict.fromkeys(valid_chs)),
                    source="href",
                )

    verses: list[str] = []
    if id_param:
        # Format like "p3-p12", "p3-12", "p1,p4-p7,p11", "p3"
        for token in id_param.split(","):
            token = token.strip()
            m_prange = re.fullmatch(r"p(\d+)-p?(\d+)", token)
            if m_prange:
                v1, v2 = int(m_prange.group(1)), int(m_prange.group(2))
                verses.extend(expand_verse_range(book, chapter, v1, chapter, v2))
                continue
            m_psingle = re.fullmatch(r"p(\d+)", token)
            if m_psingle:
                v = int(m_psingle.group(1))
                if is_valid_verse(book, chapter, v):
                    verses.append(f"{book} {chapter}:{v}")
                continue
    elif parsed.fragment:
        m_frag = re.fullmatch(r"p(\d+)", parsed.fragment.strip())
        if m_frag:
            v = int(m_frag.group(1))
            if is_valid_verse(book, chapter, v):
                verses.append(f"{book} {chapter}:{v}")

    if verses:
        deduped = tuple(dict.fromkeys(verses))
        return Citation(book=book, raw=raw, verses=deduped, source="href")

    return Citation(book=book, raw=raw, chapters=(f"{book} {chapter}",), source="href")


def extract_citations_from_text(
    text: str,
    *,
    case_sensitive_book: bool = True,
    allow_chapter_only: bool = True,
) -> list[Citation]:
    """Extract all supported scripture citations from free text.

    In prose (case_sensitive_book=True), book names must be capitalized so words
    like "mark 2" don't false-positive. In user queries, set case_sensitive_book=False.
    """
    citations: list[Citation] = []
    seen_keys: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()

    # 1. Extract any embedded churchofjesuschrist.org scripture URLs (great for share sheets!)
    for m_url in _SCRIPTURE_URL_RE.finditer(text):
        cit = parse_scripture_href(m_url.group(0))
        if cit is not None:
            sig = (cit.book, cit.verses, cit.chapters)
            if sig not in seen_keys:
                seen_keys.add(sig)
                citations.append(cit)

    # 2. Regex extraction over text (strip URLs first so path numbers aren't double-parsed)
    cleaned_text = _SCRIPTURE_URL_RE.sub(" ", text)
    pattern = _CITATION_RE_SENSITIVE if case_sensitive_book else _CITATION_RE_INSENSITIVE

    for m in pattern.finditer(cleaned_text):
        book_raw = m.group("book")
        book = normalize_book(book_raw)
        if not book:
            continue

        # Safety guards against stray prefixes (e.g., "Joseph Smith—Matthew" matched as "Matt")
        prefix = cleaned_text[max(0, m.start() - 20) : m.start()]
        if book == "John" and _ORDINAL_BEFORE_RE.search(prefix):
            continue
        if book == "Matt" and _JSM_BEFORE_RE.search(prefix):
            continue

        spec = m.group("spec").strip()
        raw_full = f"{book_raw} {spec}"

        all_verses: list[str] = []
        all_chapters: list[str] = []
        for seg in spec.split(";"):
            seg = seg.strip()
            if not seg:
                continue
            v_list, ch_list = _parse_spec_segment(book, seg)
            all_verses.extend(v_list)
            if allow_chapter_only:
                all_chapters.extend(ch_list)

        if not all_verses and not all_chapters:
            continue

        verses_t = tuple(dict.fromkeys(all_verses))
        chapters_t = tuple(dict.fromkeys(all_chapters)) if not verses_t else ()
        sig = (book, verses_t, chapters_t)
        if sig not in seen_keys:
            seen_keys.add(sig)
            citations.append(
                Citation(
                    book=book,
                    raw=raw_full,
                    verses=verses_t,
                    chapters=chapters_t,
                    source="regex",
                )
            )

    return citations


# Matches a bare scripture citation (any Bible/BoM/D&C/PGP book + chapter[:verse]) with no prose text
_BARE_SCRIPTURE_REF_RE = re.compile(
    r"^\s*(?:(?:[1234]|1st|2nd|3rd|4th|I{1,3}|IV|First|Second|Third|Fourth)\s+)?"
    r"[A-Za-z][A-Za-z.\-\u2013\u2014&\s]{1,36}\s+"
    r"\d+(?:\s*:\s*\d+(?:\s*[-\u2013\u2014,;\s]+\d+(?:\s*:\s*\d+)?)*|\s*[-\u2013\u2014]\s*\d+)?\s*$",
)


def is_bare_scripture_reference(query: str) -> bool:
    """Return True if query looks like a bare 'Book Ch:V' reference with no prose text."""
    return bool(_BARE_SCRIPTURE_REF_RE.fullmatch(query.strip()))


def parse_user_query(query: str) -> list[Citation]:
    """Parse a user query or pasted Gospel Library share text (case-insensitive)."""
    citations = extract_citations_from_text(
        query,
        case_sensitive_book=False,
        allow_chapter_only=True,
    )
    if not citations:
        # Allow standalone single-chapter book queries (e.g., "Joseph Smith -- Matthew", "JS-M", "Philemon", "Jude")
        m_single = _BARE_SINGLE_CHAPTER_RE.search(query)
        if m_single:
            trailing = query[m_single.end() :].lstrip()
            if not re.match(r"^\d+", trailing):
                book = normalize_book(m_single.group("book"))
                if book in SINGLE_CHAPTER_BOOKS:
                    citations.append(
                        Citation(
                            book=book,
                            raw=m_single.group("book").strip(),
                            chapters=(f"{book} 1",),
                            source="regex",
                        )
                    )
    return citations
