"""New Testament Gospel reference parser, normalizer, and expander.

Handles:
1. Structured churchofjesuschrist.org scripture hrefs
   (e.g. /study/scriptures/nt/matt/5?lang=eng&id=p3-p12#p3)
2. Free-text scripture citations in Jesus the Christ prose/footnotes and user queries
   (e.g. "Matt. 5:3-12", "Luke 2:1, 4-7, 11", "John 1:1-5; 14:6",
   "Matt. 26:36-27:2", "Matt. 5-7", Gospel Library share snippets)
3. Strict KJV chapter/verse bounds validation (3,779 total Gospel verses)
4. Protection against false positives like "1 John 4:8" / "I John 3:2" / "John the Baptist"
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

# Supported scripture chapter -> verse count map
# (Four Gospels + 3 Nephi 11-30 + Joseph Smith—Matthew 1).
SCRIPTURE_CHAPTER_VERSES: dict[str, dict[int, int]] = {
    **{
        book: {ch: count for ch, count in enumerate(counts, 1)}
        for book, counts in GOSPEL_VERSE_COUNTS.items()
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

BOOK_FULL_NAME: dict[str, str] = {
    "Matt": "Matthew",
    "Mark": "Mark",
    "Luke": "Luke",
    "John": "John",
    "3 Ne": "3 Nephi",
    "JS-M": "Joseph Smith—Matthew",
}

URL_SLUG_TO_BOOK: dict[tuple[str, str], str] = {
    ("nt", "matt"): "Matt",
    ("nt", "mark"): "Mark",
    ("nt", "luke"): "Luke",
    ("nt", "john"): "John",
    ("bofm", "3-ne"): "3 Ne",
    ("pgp", "js-m"): "JS-M",
}

BOOK_ALIASES: dict[str, str] = {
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
    "3 nephi": "3 Ne",
    "3 ne": "3 Ne",
    "3ne": "3 Ne",
    "3rd nephi": "3 Ne",
    "3rd ne": "3 Ne",
    "iii nephi": "3 Ne",
    "iii ne": "3 Ne",
    "third nephi": "3 Ne",
    "third ne": "3 Ne",
    "joseph smith matthew": "JS-M",
    "joseph smith matt": "JS-M",
    "js-m": "JS-M",
    "js m": "JS-M",
    "jsm": "JS-M",
    "js-matt": "JS-M",
    "js matt": "JS-M",
    "js-matthew": "JS-M",
    "js matthew": "JS-M",
}

DASH_CHARS = r"[\-\u2010\u2011\u2012\u2013\u2014\u2212]"

# Matches a Gospel book name NOT preceded by 1/2/3/I/II/III/First/Second/Third (blocks 1-3 John).
_NO_EPISTLE_PREFIX = (
    r"(?<!\b1\s)(?<!\b2\s)(?<!\b3\s)"
    r"(?<!\b1st\s)(?<!\b2nd\s)(?<!\b3rd\s)"
    r"(?<!\bI\s)(?<!\bII\s)(?<!\bIII\s)"
    r"(?<!\bFirst\s)(?<!\bSecond\s)(?<!\bThird\s)"
    r"(?<!\bfirst\s)(?<!\bsecond\s)(?<!\bthird\s)"
)

_JSM_BOOK_PATTERN = (
    rf"(?:Joseph\s+Smith(?:\s*{DASH_CHARS}+\s*|\s+)(?:Matthew|Matt\.?)"
    rf"|J\.?S\.?(?:\s*{DASH_CHARS}+\s*|\s+)(?:Matthew|Matt\.?|M\.?)|JSM\.?)"
)

_BOOK_PATTERN = (
    rf"(?:{_JSM_BOOK_PATTERN}"
    r"|(?:3|3rd|III|Third)\s+(?:Nephi|Ne\.?)|3Ne\.?"
    r"|(?:St\.?\s+)?(?:Matthew|Matt\.?|Mat\.?|Mt\.?|Mark|Mrk\.?|Mk\.?|Luke|Luk\.?|Lk\.?|John|Jhn\.?|Jn\.?))"
)

_BARE_JSM_RE = re.compile(rf"(?<![A-Za-z0-9])(?P<book>{_JSM_BOOK_PATTERN})(?![A-Za-z0-9])", re.IGNORECASE)

# After a book name, capture the chapter/verse spec sequence (may include semicolons for same book,
# e.g., "Matt. 5:3–12; 6:9–13" or "Luke 2:1, 4–7, 11").
# Stops before another book name or prose words.
_SPEC_UNIT = (
    rf"\d+(?:\s*:\s*\d+(?:\s*{DASH_CHARS}\s*(?:\d+\s*:\s*)?\d+)?"
    rf"(?:\s*,\s*(?:\d+\s*:\s*)?\d+(?:\s*{DASH_CHARS}\s*(?:\d+\s*:\s*)?\d+)?)*"
    rf"|\s*{DASH_CHARS}\s*\d+)?"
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

# Detects an epistle ordinal or "Joseph Smith—" immediately before a match start
_EPISTLE_BEFORE_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])(?:[123]|1st|2nd|3rd|I{1,3}|First|Second|Third)\s+$",
    re.IGNORECASE,
)

_JSM_BEFORE_RE = re.compile(
    rf"(?:Joseph\s+Smith|JS)\s*{DASH_CHARS}\s*$",
    re.IGNORECASE,
)

# URL regex for churchofjesuschrist.org supported scripture links (useful for share sheets!)
_SCRIPTURE_URL_RE = re.compile(
    r"(?:https?://(?:www\.)?churchofjesuschrist\.org)?/study/scriptures/(?:nt/(?:matt|mark|luke|john)|bofm/3-ne|pgp/js-m)/\d+(?:\?[^\s\"'<>)]*)?(?:#[^\s\"'<>)]*)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Citation:
    """A parsed and expanded Gospel citation."""

    book: str  # Canonical short name: Matt, Mark, Luke, John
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
            parts = ch_key.split()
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
    # Clamp start/end verses to valid bounds only if start is valid
    if not is_valid_verse(book, start_ch, start_v):
        return []
    end_max = max_verse(book, end_ch)
    assert end_max is not None
    if end_v > end_max:
        # Reject clearly bogus verse numbers (e.g. a year or page number)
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
        # Split into chapter and verse-list part at the first colon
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
            # Match chapter:verse (optionally range) after a comma, e.g. "7:33, 8:23" or "7:33, 8:23-25"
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

            # Match either cross-chapter range "36-27:2", same-chapter range "3-12", or single verse "3"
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

    # No colon: either chapter range "5-7" or single chapter "5"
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
    """Parse a churchofjesuschrist.org NT Gospel href into a Citation.

    Examples:
        /study/scriptures/nt/matt/5?lang=eng&id=p3-p12#p3
        /study/scriptures/nt/luke/2?lang=eng&id=p1%2Cp4-p7%2Cp11#p1
        /study/scriptures/nt/john/3?lang=eng
    """
    parsed = urlparse(href)
    path = parsed.path.rstrip("/")
    m = re.search(
        r"/study/scriptures/(nt|bofm|pgp)/(matt|mark|luke|john|3-ne|js-m)/(\d+)$",
        path,
        re.IGNORECASE,
    )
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

    # Check if anchor_text specifies a multi-chapter range (e.g. "Matt. 5–7", "3 Nephi 11–18")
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
    """Extract all New Testament Gospel citations from free text.

    In prose (case_sensitive_book=True), book names must be capitalized so words
    like "mark 2" don't false-positive. In user queries, set case_sensitive_book=False.
    """
    citations: list[Citation] = []
    seen_keys: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()

    # 1. Also extract any embedded churchofjesuschrist.org scripture URLs (great for share sheets!)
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

        # Block epistles of John and Pearl of Great Price "Joseph Smith—Matthew"
        prefix = cleaned_text[max(0, m.start() - 20) : m.start()]
        if book == "John" and _EPISTLE_BEFORE_RE.search(prefix):
            continue
        if book == "Matt" and _JSM_BEFORE_RE.search(prefix):
            continue

        spec = m.group("spec").strip()
        raw_full = f"{book_raw} {spec}"

        # Split by semicolon so "Matt. 5:3-12; 6:9-13" produces clean per-segment citations
        # while still preserving valid chapter/verse specs.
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
        # Allow standalone "Joseph Smith -- Matthew" / "JS-M" (single-chapter book)
        m_jsm = _BARE_JSM_RE.search(query)
        if m_jsm:
            # Make sure user didn't pass an invalid verse/chapter number after it (e.g. "JS-M 1:99" or "JS-M 2:1")
            trailing = query[m_jsm.end() :].lstrip()
            if not re.match(r"^\d+", trailing):
                citations.append(
                    Citation(
                        book="JS-M",
                        raw=m_jsm.group("book").strip(),
                        chapters=("JS-M 1",),
                        source="regex",
                    )
                )
    return citations
