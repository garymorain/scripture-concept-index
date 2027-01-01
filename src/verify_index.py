"""Automated link, anchor, copyright-guardrail, and schema integrity verification for library_index.json."""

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

from adapters.registry import SOURCE_REGISTRY
from ref_parser import (
    CANONICAL_CHAPTER_KEY_RE,
    CANONICAL_VERSE_KEY_RE,
    SCRIPTURE_CHAPTER_VERSES,
    is_valid_chapter,
    is_valid_verse,
)

DEFAULT_INDEX_PATH = Path("data/index/library_index.json")
LEGACY_INDEX_PATH = Path("data/index/jtc_index.json")
DEFAULT_API_META_PATH = Path("api/data/library_metadata.json")


def verify_serving_metadata_copyright(meta_path: Path) -> list[str]:
    """Verify api/data/library_metadata.json contains zero snippets for non-redistributable sources."""
    errors: list[str] = []
    if not meta_path.exists():
        return errors
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    sources = data.get("sources") or {}
    for p in data.get("paragraphs") or []:
        sid = p.get("src")
        src_cfg = sources.get(sid) or {}
        if not src_cfg.get("redistributable_text", False) and p.get("snippet"):
            errors.append(
                f"Copyright guardrail violation in {meta_path}: {p.get('pid')} ({sid}) has non-empty snippet"
            )
    return errors


def verify_index_offline(
    index_path: Path,
    html_dirs: dict[str, Path] | None = None,
) -> tuple[list[str], dict]:
    """Validate Schema v4.0 (or legacy v1/v2) bounds, anchors, scores, and copyright guardrails."""
    errors: list[str] = []
    data = json.loads(index_path.read_text(encoding="utf-8"))
    is_v4 = "sources" in data and "units" in data

    required_keys = (
        ("meta", "sources", "units", "paragraphs", "verses", "chapter_refs")
        if is_v4
        else ("meta", "chapters", "paragraphs", "verses", "chapter_refs")
    )
    for key in required_keys:
        if key not in data:
            errors.append(f"Missing top-level key: {key}")
    if errors:
        return errors, {}

    paragraphs = data["paragraphs"]
    verses = data["verses"]
    chapter_refs = data["chapter_refs"]
    phase = data["meta"].get("phase", 1)
    min_score = (data["meta"].get("hybrid") or {}).get("min_score", 0.0)

    if is_v4:
        sources = data["sources"]
        units = data["units"]
    else:
        sources = {
            "jtc": {
                "id": "jtc",
                "base_url": data["meta"]["base_url"],
                "redistributable_text": True,
            }
        }
        units = {"jtc": data["chapters"]}

    # 1. Load valid pN anchors from cached HTML for each indexed source
    html_anchors: dict[tuple[str, str], set[str]] = {}
    for sid, unit_map in units.items():
        if html_dirs and sid in html_dirs:
            src_dir = html_dirs[sid]
        elif sid in SOURCE_REGISTRY:
            src_dir = SOURCE_REGISTRY[sid].default_html_dir
        else:
            continue
        if not src_dir.exists():
            continue
        for uid, u_info in unit_map.items():
            html_file = src_dir / f"{u_info['slug']}.html"
            if not html_file.exists():
                errors.append(f"Missing cached HTML for verification: {html_file}")
                continue
            soup = BeautifulSoup(html_file.read_text(encoding="utf-8"), "lxml")
            html_anchors[(sid, str(uid))] = {
                el["id"] for el in soup.find_all("p", id=re.compile(r"^p(?:\d+|_[A-Za-z0-9]+)$"))
            }

    # 2. Verify every paragraph entry (unit existence, HTML anchor, and copyright guardrail!)
    for pid, p_info in paragraphs.items():
        sid = p_info["src"] if is_v4 else "jtc"
        uid = str(p_info["unit"]) if is_v4 else str(p_info["ch"])
        p_id = p_info.get("p")
        if sid not in sources:
            errors.append(f"Paragraph {pid} references unknown source {sid}")
            continue
        if uid not in units.get(sid, {}):
            errors.append(f"Paragraph {pid} references unknown unit {sid}:{uid}")
            continue
        if html_anchors and (sid, uid) in html_anchors and p_id not in html_anchors[(sid, uid)]:
            errors.append(f"Anchor {p_id} not found in cached HTML for {sid}:{uid}")

        is_redist = bool(sources[sid].get("redistributable_text", False))
        if is_redist:
            if not p_info.get("snippet"):
                errors.append(f"Empty snippet for public-domain paragraph {pid}")
        else:
            if p_info.get("snippet"):
                errors.append(
                    f"Copyright guardrail violation: non-redistributable paragraph {pid} ({sid}) contains snippet text"
                )

    # 3. Verify every verse key and hit reference
    by_book_total = Counter()
    by_book_exact = Counter()
    by_source_verses: dict[str, set[str]] = {sid: set() for sid in sources}
    for v_key, hits in verses.items():
        m = CANONICAL_VERSE_KEY_RE.fullmatch(v_key)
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
                continue
            if pid in seen_pids:
                errors.append(f"Duplicate pid {pid} in verse {v_key}")
            seen_pids.add(pid)

            sid = paragraphs[pid]["src"] if is_v4 else "jtc"
            by_source_verses.setdefault(sid, set()).add(v_key)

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

    # 4. Verify chapter_refs
    for ch_key, hits in chapter_refs.items():
        m = CANONICAL_CHAPTER_KEY_RE.fullmatch(ch_key)
        if not m or not is_valid_chapter(m.group(1), int(m.group(2))):
            errors.append(f"Invalid chapter_ref key: {ch_key}")
            continue
        for h in hits:
            if h["pid"] not in paragraphs:
                errors.append(f"Chapter ref {ch_key} points to missing pid {h['pid']}")

    coverage: dict = {
        "_phase": phase,
        "_by_source_verses": {sid: len(vs) for sid, vs in by_source_verses.items()},
    }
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
    """Verify a random sample of generated deep-link URLs across all sources live."""
    errors: list[str] = []
    data = json.loads(index_path.read_text(encoding="utf-8"))
    is_v4 = "sources" in data and "units" in data
    pids = list(data["paragraphs"].keys())
    rng = random.Random(seed)
    chosen = rng.sample(pids, min(sample_size, len(pids)))

    session = requests.Session()
    session.headers.update({"User-Agent": "ScriptureConceptIndex/0.4 (link sanity check)"})

    for pid in chosen:
        p = data["paragraphs"][pid]
        if is_v4:
            sid = p["src"]
            base_url = data["sources"][sid]["base_url"]
            slug = data["units"][sid][str(p["unit"])]["slug"]
        else:
            base_url = data["meta"]["base_url"]
            slug = data["chapters"][str(p["ch"])]["slug"]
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
    parser = argparse.ArgumentParser(description="Verify library_index.json integrity, anchors, and copyright guardrails.")
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument("--api-meta", type=Path, default=DEFAULT_API_META_PATH)
    parser.add_argument(
        "--live-sample",
        type=int,
        default=0,
        help="Also fetch N random deep-link URLs live from churchofjesuschrist.org.",
    )
    args = parser.parse_args()

    index_path = args.index or (DEFAULT_INDEX_PATH if DEFAULT_INDEX_PATH.exists() else LEGACY_INDEX_PATH)
    errors, coverage = verify_index_offline(index_path)
    errors.extend(verify_serving_metadata_copyright(args.api_meta))

    phase = coverage.pop("_phase", 1)
    by_src = coverage.pop("_by_source_verses", {})
    print(f"Scripture Verse Coverage (Phase {phase}, {index_path}):")
    if by_src:
        print("  Verses covered by source:", ", ".join(f"{k}={v}" for k, v in by_src.items()))
    for book, info in coverage.items():
        print(
            f"  {book:6s}: {info['indexed']:4d} / {info['total']:4d} ({info['pct']:5.1f}% total | "
            f"{info['exact']:4d} exact = {info['exact_pct']:5.1f}%)"
        )

    if args.live_sample > 0:
        print(f"\nRunning live URL & anchor check on {args.live_sample} sampled links...")
        errors.extend(verify_live_sample(index_path, args.live_sample))

    if errors:
        print(f"\nFAILED with {len(errors)} error(s):")
        for e in errors[:20]:
            print(f"  - {e}")
        sys.exit(1)

    print("\nPASSED: All schema checks, verse bounds, conceptual scores, copyright guardrails, and paragraph anchors verified.")


if __name__ == "__main__":
    main()
