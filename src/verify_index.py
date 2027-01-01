"""Automated link, anchor, and schema integrity verification for data/index/jtc_index.json."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from ref_parser import SCRIPTURE_CHAPTER_VERSES, is_valid_chapter, is_valid_verse

DEFAULT_INDEX_PATH = Path("data/index/jtc_index.json")
DEFAULT_HTML_DIR = Path("data/raw/jtc_html")


def verify_index_offline(index_path: Path, html_dir: Path) -> tuple[list[str], dict]:
    """Validate schema, verse bounds, conceptual scores, and every pN anchor against cached HTML."""
    errors: list[str] = []
    data = json.loads(index_path.read_text(encoding="utf-8"))

    for key in ("meta", "chapters", "paragraphs", "verses", "chapter_refs"):
        if key not in data:
            errors.append(f"Missing top-level key: {key}")
    if errors:
        return errors, {}

    chapters = data["chapters"]
    paragraphs = data["paragraphs"]
    verses = data["verses"]
    chapter_refs = data["chapter_refs"]
    phase = data["meta"].get("phase", 1)
    min_score = (data["meta"].get("hybrid") or {}).get("min_score", 0.0)

    # 1. Verify all 42 chapters exist
    for ch in range(1, 43):
        if str(ch) not in chapters:
            errors.append(f"Missing chapter {ch} in chapters table")

    # 2. Load valid paragraph IDs from cached HTML for exact anchor verification
    html_anchors: dict[int, set[str]] = {}
    if html_dir.exists():
        for ch_str, ch_info in chapters.items():
            html_file = html_dir / f"{ch_info['slug']}.html"
            if not html_file.exists():
                errors.append(f"Missing cached HTML for verification: {html_file}")
                continue
            soup = BeautifulSoup(html_file.read_text(encoding="utf-8"), "lxml")
            html_anchors[int(ch_str)] = {
                el["id"] for el in soup.find_all("p", id=re.compile(r"^p\d+$"))
            }

    # 3. Verify every paragraph entry
    for pid, p_info in paragraphs.items():
        ch = p_info.get("ch")
        p_id = p_info.get("p")
        if str(ch) not in chapters:
            errors.append(f"Paragraph {pid} references unknown chapter {ch}")
            continue
        if html_anchors and p_id not in html_anchors.get(ch, set()):
            errors.append(f"Anchor {p_id} not found in cached HTML for chapter {ch}")
        if not p_info.get("snippet"):
            errors.append(f"Empty snippet for paragraph {pid}")

    # 4. Verify every verse key and hit reference
    by_book_total = Counter()
    by_book_exact = Counter()
    for v_key, hits in verses.items():
        m = re.fullmatch(r"(Matt|Mark|Luke|John|3 Ne|JS-M) (\d+):(\d+)", v_key)
        if not m:
            errors.append(f"Malformed verse key: {v_key}")
            continue
        book, ch_i, v_i = m.group(1), int(m.group(2)), int(m.group(3))
        if not is_valid_verse(book, ch_i, v_i):
            errors.append(f"Out-of-bounds scripture verse key: {v_key}")
            continue
        by_book_total[book] += 1
        if not hits:
            errors.append(f"Empty hit list for verse {v_key}")

        seen_pids: set[str] = set()
        has_exact = False
        for h in hits:
            pid = h.get("pid")
            if pid not in paragraphs:
                errors.append(f"Verse {v_key} points to missing pid {pid}")
            if pid in seen_pids:
                errors.append(f"Duplicate pid {pid} in verse {v_key}")
            seen_pids.add(pid)

            mtype = h.get("match_type")
            if mtype == "exact":
                has_exact = True
                if not h.get("cite") or not h.get("origin"):
                    errors.append(f"Exact hit missing cite/origin in {v_key} -> {pid}")
                if "score" in h:
                    sc = h["score"]
                    if not isinstance(sc, (int, float)) or not (0.0 <= sc <= 1.0):
                        errors.append(f"Invalid exact score {sc!r} in {v_key} -> {pid}")
            elif mtype == "conceptual":
                sc = h.get("score")
                if not isinstance(sc, (int, float)) or not (0.0 <= sc <= 1.0):
                    errors.append(f"Invalid conceptual score {sc!r} in {v_key} -> {pid}")
                elif sc + 1e-4 < min_score:
                    errors.append(f"Conceptual score {sc} below min_score {min_score} in {v_key} -> {pid}")
            else:
                errors.append(f"Unknown match_type {mtype!r} in {v_key} -> {pid}")

        if has_exact:
            by_book_exact[book] += 1

    # 5. Verify chapter_refs
    for ch_key, hits in chapter_refs.items():
        m = re.fullmatch(r"(Matt|Mark|Luke|John|3 Ne|JS-M) (\d+)", ch_key)
        if not m or not is_valid_chapter(m.group(1), int(m.group(2))):
            errors.append(f"Invalid chapter_ref key: {ch_key}")
            continue
        for h in hits:
            if h["pid"] not in paragraphs:
                errors.append(f"Chapter ref {ch_key} points to missing pid {h['pid']}")

    coverage = {"_phase": phase}
    for book, ch_map in SCRIPTURE_CHAPTER_VERSES.items():
        total = sum(ch_map.values())
        covered = by_book_total[book]
        exact_cov = by_book_exact[book]
        coverage[book] = {
            "exact": exact_cov,
            "indexed": covered,
            "total": total,
            "exact_pct": round(100.0 * exact_cov / total, 1),
            "pct": round(100.0 * covered / total, 1),
        }
    total_all = sum(sum(ch_map.values()) for ch_map in SCRIPTURE_CHAPTER_VERSES.values())
    total_cov = sum(by_book_total.values())
    total_exact = sum(by_book_exact.values())
    coverage["ALL"] = {
        "exact": total_exact,
        "indexed": total_cov,
        "total": total_all,
        "exact_pct": round(100.0 * total_exact / total_all, 1),
        "pct": round(100.0 * total_cov / total_all, 1),
    }

    return errors, coverage


def verify_live_sample(index_path: Path, sample_size: int, seed: int = 42) -> list[str]:
    """Optionally verify a random sample of generated deep-link URLs against live churchofjesuschrist.org."""
    errors: list[str] = []
    data = json.loads(index_path.read_text(encoding="utf-8"))
    base_url = data["meta"]["base_url"]
    chapters = data["chapters"]
    pids = list(data["paragraphs"].keys())
    rng = random.Random(seed)
    chosen = rng.sample(pids, min(sample_size, len(pids)))

    session = requests.Session()
    session.headers.update({"User-Agent": "ScriptureConceptIndex/0.2 (link sanity check)"})

    for pid in chosen:
        p = data["paragraphs"][pid]
        slug = chapters[str(p["ch"])]["slug"]
        anchor = p["p"]
        url = f"{base_url}/{slug}?lang=eng&id={anchor}#{anchor}"
        try:
            resp = session.get(url, timeout=20)
            if resp.status_code != 200:
                errors.append(f"HTTP {resp.status_code} for {url}")
                continue
            if f'id="{anchor}"' not in resp.text:
                errors.append(f"Anchor id={anchor} missing in live page {url}")
        except Exception as exc:
            errors.append(f"Request failed for {url}: {exc}")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify jtc_index.json integrity and anchors.")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--html-dir", type=Path, default=DEFAULT_HTML_DIR)
    parser.add_argument(
        "--live-sample",
        type=int,
        default=0,
        help="Also fetch N random deep-link URLs live from churchofjesuschrist.org.",
    )
    args = parser.parse_args()

    errors, coverage = verify_index_offline(args.index, args.html_dir)
    phase = coverage.pop("_phase", 1)
    print(f"Scripture Verse Coverage (Phase {phase}):")
    for book, info in coverage.items():
        if phase >= 2:
            print(
                f"  {book:4s}: {info['indexed']:4d} / {info['total']:4d} ({info['pct']:5.1f}% hybrid | "
                f"{info['exact']:4d} exact = {info['exact_pct']:5.1f}%)"
            )
        else:
            print(f"  {book:4s}: {info['indexed']:4d} / {info['total']:4d} ({info['pct']:5.1f}%)")

    if args.live_sample > 0:
        print(f"\nRunning live URL & anchor check on {args.live_sample} sampled links...")
        errors.extend(verify_live_sample(args.index, args.live_sample))

    if errors:
        print(f"\nFAILED with {len(errors)} error(s):")
        for e in errors[:20]:
            print(f"  - {e}")
        sys.exit(1)

    print("\nPASSED: All schema checks, verse bounds, conceptual scores, and paragraph anchors verified.")


if __name__ == "__main__":
    main()
