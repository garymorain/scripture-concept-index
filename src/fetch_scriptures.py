"""Fetch all 110 supported scripture chapters from churchofjesuschrist.org into data/raw/scriptures_html/.

Covers:
- Four KJV Gospels: Matthew (1-28), Mark (1-16), Luke (1-24), John (1-21)
- Book of Mormon: 3 Nephi (11-30)
- Pearl of Great Price: Joseph Smith—Matthew (1)

Caches raw HTML in gitignored data/raw/scriptures_html/ for offline parsing and local embedding only.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from ref_parser import SCRIPTURE_CHAPTER_VERSES

BASE_URL = "https://www.churchofjesuschrist.org"
DEFAULT_OUT_DIR = Path("data/raw/scriptures_html")
USER_AGENT = (
    "ScriptureConceptIndex/0.2 (personal study tool; polite rate-limited fetch)"
)

BOOK_URL_PARTS: dict[str, tuple[str, str]] = {
    "Matt": ("nt", "matt"),
    "Mark": ("nt", "mark"),
    "Luke": ("nt", "luke"),
    "John": ("nt", "john"),
    "3 Ne": ("bofm", "3-ne"),
    "JS-M": ("pgp", "js-m"),
}


def iter_chapter_targets() -> list[tuple[str, str, str, int]]:
    """Return list of (book_key, volume_slug, book_slug, chapter_num) for all 110 chapters."""
    targets: list[tuple[str, str, str, int]] = []
    for book, ch_map in SCRIPTURE_CHAPTER_VERSES.items():
        vol_slug, book_slug = BOOK_URL_PARTS[book]
        for ch_num in sorted(ch_map.keys()):
            targets.append((book, vol_slug, book_slug, ch_num))
    return targets


def _fetch_one(
    target: tuple[str, str, str, int],
    out_dir: Path,
    delay: float,
    force: bool,
) -> tuple[str, str]:
    book, vol_slug, book_slug, ch_num = target
    dest = out_dir / book_slug / f"chapter-{ch_num}.html"
    label = f"{book} {ch_num}"
    if dest.exists() and not force:
        return label, "cached"

    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/study/scriptures/{vol_slug}/{book_slug}/{ch_num}?lang=eng"

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
            resp.raise_for_status()
            resp.encoding = "utf-8"
            dest.write_text(resp.text, encoding="utf-8")
            if delay > 0:
                time.sleep(delay)
            return label, "fetched"
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"Failed to fetch {label} ({url}): {last_exc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch supported scripture chapters into data/raw/scriptures_html/."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--delay", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    targets = iter_chapter_targets()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fetched = 0
    cached = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(_fetch_one, t, args.out_dir, args.delay, args.force): t
            for t in targets
        }
        for i, fut in enumerate(as_completed(futures), 1):
            label, status = fut.result()
            if status == "fetched":
                fetched += 1
            else:
                cached += 1
            if i % 20 == 0 or i == len(targets):
                print(f"Progress: {i}/{len(targets)} (fetched={fetched}, cached={cached})")

    print(f"Done. Total chapters: {len(targets)} (fetched={fetched}, cached={cached}).")


if __name__ == "__main__":
    main()
