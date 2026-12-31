"""Fetch Jesus the Christ HTML pages from churchofjesuschrist.org into data/raw/jtc_html/.

Caches pages locally so repeated parses work completely offline.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.churchofjesuschrist.org"
BOOK_PATH = "/study/manual/jesus-the-christ"
DEFAULT_OUT_DIR = Path("data/raw/jtc_html")
USER_AGENT = (
    "ScriptureConceptIndex/0.1 (personal study tool; polite rate-limited fetch)"
)


def fetch_url(session: requests.Session, url: str) -> str:
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    resp.encoding = "utf-8"
    return resp.text


def discover_slugs_from_toc(toc_html: str) -> list[dict[str, str]]:
    """Extract ordered chapter/section slugs and titles from the TOC HTML."""
    soup = BeautifulSoup(toc_html, "lxml")
    seen: set[str] = set()
    entries: list[dict[str, str]] = []

    prefix = f"{BOOK_PATH}/"
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not href.startswith(prefix):
            continue
        # Strip query/fragment
        path_only = href.split("?", 1)[0].split("#", 1)[0].rstrip("/")
        slug = path_only[len(prefix) :]
        if not slug or "/" in slug or slug in seen:
            continue
        seen.add(slug)
        title = " ".join(a.get_text(" ", strip=True).split())
        entries.append({"slug": slug, "title": title, "path": path_only})

    return entries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch Jesus the Christ HTML pages into data/raw/jtc_html/."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory to cache HTML files.",
    )
    parser.add_argument(
        "--slugs",
        type=str,
        default="",
        help="Comma-separated slugs to fetch (e.g. 'toc,chapter-1,chapter-6'). Empty = TOC + all discovered chapters.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.4,
        help="Seconds to sleep between HTTP requests.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if cached HTML already exists.",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # Always ensure TOC is fetched first
    toc_path = out_dir / "toc.html"
    if args.force or not toc_path.exists():
        toc_url = f"{BASE_URL}{BOOK_PATH}?lang=eng"
        print(f"Fetching TOC: {toc_url}")
        toc_html = fetch_url(session, toc_url)
        toc_path.write_text(toc_html, encoding="utf-8")
        time.sleep(args.delay)
    else:
        toc_html = toc_path.read_text(encoding="utf-8")
        print(f"Using cached TOC: {toc_path}")

    discovered = discover_slugs_from_toc(toc_html)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(discovered, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Discovered {len(discovered)} pages in TOC -> {manifest_path}")

    if args.slugs:
        requested = [s.strip() for s in args.slugs.split(",") if s.strip() and s.strip() != "toc"]
    else:
        if discovered:
            requested = [entry["slug"] for entry in discovered]
        else:
            # Fallback if TOC is JS-rendered
            requested = [f"chapter-{i}" for i in range(1, 43)]

    fetched = 0
    skipped = 0
    for slug in requested:
        dest = out_dir / f"{slug}.html"
        if dest.exists() and not args.force:
            skipped += 1
            continue
        url = urljoin(BASE_URL, f"{BOOK_PATH}/{slug}?lang=eng")
        print(f"Fetching {slug}: {url}")
        html = fetch_url(session, url)
        dest.write_text(html, encoding="utf-8")
        fetched += 1
        time.sleep(args.delay)

    print(f"Done. Fetched {fetched}, cached/skipped {skipped}.")


if __name__ == "__main__":
    main()
