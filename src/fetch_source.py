"""Fetch raw HTML pages for one or more registered Gospel Library sources into data/raw/.

Examples:
    .venv/bin/python src/fetch_source.py --sources ntsm
    .venv/bin/python src/fetch_source.py --sources jtc,ntsm
"""

from __future__ import annotations

import argparse
from pathlib import Path

from adapters.registry import get_adapters, list_source_ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch raw HTML pages for registered Gospel Library sources."
    )
    parser.add_argument(
        "--sources",
        type=str,
        default=",".join(list_source_ids()),
        help=f"Comma-separated source IDs (available: {', '.join(list_source_ids())}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional override output directory (only valid when fetching a single source).",
    )
    parser.add_argument(
        "--slugs",
        type=str,
        default="",
        help="Optional comma-separated slugs or unit IDs to fetch.",
    )
    parser.add_argument("--delay", type=float, default=0.15)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source_ids = [s.strip() for s in args.sources.split(",") if s.strip()]
    adapters = get_adapters(source_ids)
    slug_list = [s.strip() for s in args.slugs.split(",") if s.strip()] or None

    if args.out_dir and len(adapters) > 1:
        raise SystemExit("--out-dir can only be used when fetching a single source.")

    for adapter in adapters:
        print(f"Fetching source '{adapter.config.id}' ({adapter.config.title})...")
        entries = adapter.fetch(
            out_dir=args.out_dir,
            force=args.force,
            delay=args.delay,
            slugs=slug_list,
        )
        print(f"[{adapter.config.id}] Ready ({len(entries)} units discovered).")


if __name__ == "__main__":
    main()
