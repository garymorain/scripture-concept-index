"""Export compact Phase 3 serving bundle into api/data/ for Google Cloud Run functions.

Produces (gitignored):
  - api/data/jtc_embeddings.npy   (1626 x 768 float16, L2-normalized, ~2.38 MB)
  - api/data/jtc_metadata.json    (chapters + ordered 1626 paragraph records, ~400 KB)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from parse_jtc import BASE_URL, make_snippet

DEFAULT_CORPUS = Path("data/raw/jtc_paragraphs.jsonl")
DEFAULT_EMBED_DIR = Path("data/index")
DEFAULT_OUT_DIR = Path("api/data")


def export_bundle(
    corpus_path: Path = DEFAULT_CORPUS,
    embed_dir: Path = DEFAULT_EMBED_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    jtc_npy = embed_dir / "jtc_embeddings.npy"
    jtc_meta_path = embed_dir / "jtc_embedding_meta.json"
    for p in (corpus_path, jtc_npy, jtc_meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required Phase 2 artifact: {p}")

    emb_meta = json.loads(jtc_meta_path.read_text(encoding="utf-8"))
    ordered_pids: list[str] = emb_meta["ids"]

    rows_by_pid: dict[str, dict] = {}
    chapters: dict[str, dict[str, str]] = {}
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows_by_pid[r["pid"]] = r
        ch_key = str(r["chapter"])
        if ch_key not in chapters:
            chapters[ch_key] = {"slug": r["slug"], "title": r["chapter_title"]}

    ordered_paragraphs: list[dict] = []
    for pid in ordered_pids:
        r = rows_by_pid[pid]
        entry: dict = {
            "pid": pid,
            "ch": r["chapter"],
            "p": r["paragraph_id"],
            "section": r["section"],
            "snippet": make_snippet(r["text"]),
        }
        if r.get("heading"):
            entry["heading"] = r["heading"]
        ordered_paragraphs.append(entry)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_npy = out_dir / "jtc_embeddings.npy"
    shutil.copy2(jtc_npy, out_npy)

    meta_out = {
        "schema_version": "3.0",
        "model": emb_meta["model"],
        "dim": emb_meta["dim"],
        "task_type_query": "RETRIEVAL_QUERY",
        "base_url": BASE_URL,
        "count": len(ordered_paragraphs),
        "chapters": dict(sorted(chapters.items(), key=lambda kv: int(kv[0]))),
        "paragraphs": ordered_paragraphs,
    }
    out_meta = out_dir / "jtc_metadata.json"
    out_meta.write_text(
        json.dumps(meta_out, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    return out_npy, out_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact Phase 3 bundle into api/data/.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--embed-dir", type=Path, default=DEFAULT_EMBED_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_npy, out_meta = export_bundle(args.corpus, args.embed_dir, args.out_dir)
    print(
        f"Exported Phase 3 bundle: {out_npy} ({out_npy.stat().st_size / 1024 / 1024:.2f} MB), "
        f"{out_meta} ({out_meta.stat().st_size / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
