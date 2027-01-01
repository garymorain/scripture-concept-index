"""Export unified Phase 4 serving bundle into api/data/ for Google Cloud Run functions.

Produces (gitignored):
  - api/data/library_embeddings.npy   (N_total x 768 float16, L2-normalized unified matrix)
  - api/data/library_metadata.json    (Schema v4.0 sources, units, ordered paragraph metadata)

Copyright enforcement:
- Only sources with redistributable_text=True include 'snippet' in library_metadata.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from adapters.base import make_snippet
from adapters.registry import get_adapters, list_source_ids

DEFAULT_EMBED_DIR = Path("data/index")
DEFAULT_OUT_DIR = Path("api/data")


def export_library_bundle(
    source_ids: list[str] | None = None,
    *,
    embed_dir: Path = DEFAULT_EMBED_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    adapters = get_adapters(source_ids)

    matrices: list[np.ndarray] = []
    sources_out: dict[str, dict] = {}
    units_out: dict[str, dict[str, dict]] = {}
    ordered_paragraphs: list[dict] = []
    counts_by_source: dict[str, int] = {}
    model: str | None = None
    dim: int | None = None

    for adapter in adapters:
        sid = adapter.config.id
        npy_path = embed_dir / f"{sid}_embeddings.npy"
        meta_path = embed_dir / f"{sid}_embedding_meta.json"
        corpus_path = adapter.default_corpus_path

        if not npy_path.exists() or not meta_path.exists():
            print(f"[{sid}] Skipping serving bundle export (no embeddings found in {embed_dir}).")
            continue
        if not corpus_path.exists():
            raise FileNotFoundError(f"Missing corpus JSONL for '{sid}': {corpus_path}")

        emb_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if model is None:
            model = emb_meta["model"]
            dim = int(emb_meta["dim"])
        elif emb_meta["model"] != model or int(emb_meta["dim"]) != dim:
            raise ValueError(
                f"Incompatible embedding space for '{sid}': {emb_meta['model']} d={emb_meta['dim']} "
                f"vs {model} d={dim}."
            )

        mat = np.load(npy_path).astype(np.float16)
        raw_ids: list[str] = emb_meta["ids"]
        prefix = f"{sid}:"
        ordered_pids = [i if i.startswith(prefix) else f"{prefix}{i}" for i in raw_ids]

        rows_by_pid: dict[str, dict] = {}
        unit_meta_map: dict[str, dict] = {}
        for line in corpus_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            pid = r["pid"] if r["pid"].startswith(prefix) else f"{prefix}{r['pid']}"
            rows_by_pid[pid] = r
            uid = str(r.get("unit_id") if "unit_id" in r else r["chapter"])
            if uid not in unit_meta_map:
                unit_meta_map[uid] = {
                    "slug": r["slug"],
                    "title": r.get("unit_title") or r.get("chapter_title", ""),
                    "label": r.get("unit_label") or f"{adapter.config.unit_label} {uid}",
                    "order": int(uid) if uid.isdigit() else len(unit_meta_map) + 1,
                }

        for pid in ordered_pids:
            r = rows_by_pid[pid]
            uid = str(r.get("unit_id") if "unit_id" in r else r["chapter"])
            entry: dict = {
                "pid": pid,
                "src": sid,
                "unit": uid,
                "p": r["paragraph_id"],
                "section": r["section"],
            }
            if r.get("heading"):
                entry["heading"] = r["heading"]
            # Strict copyright guardrail: only public-domain/redistributable sources include snippet
            if adapter.config.redistributable_text:
                entry["snippet"] = make_snippet(r["text"])
            ordered_paragraphs.append(entry)

        matrices.append(mat)
        sources_out[sid] = adapter.config.to_dict()
        units_out[sid] = dict(
            sorted(unit_meta_map.items(), key=lambda kv: kv[1]["order"])
        )
        counts_by_source[sid] = len(ordered_pids)

    if not matrices or model is None or dim is None:
        raise FileNotFoundError(
            f"No source embeddings found in {embed_dir}. Run `.venv/bin/python src/embed_corpus.py` first."
        )

    unified_mat = np.vstack(matrices).astype(np.float16)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npy = out_dir / "library_embeddings.npy"
    np.save(out_npy, unified_mat)

    meta_out = {
        "schema_version": "4.0",
        "phase": 4,
        "model": model,
        "dim": dim,
        "task_type_query": "RETRIEVAL_QUERY",
        "count": len(ordered_paragraphs),
        "counts_by_source": counts_by_source,
        "sources": sources_out,
        "units": units_out,
        "paragraphs": ordered_paragraphs,
    }
    out_meta = out_dir / "library_metadata.json"
    out_meta.write_text(
        json.dumps(meta_out, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    return out_npy, out_meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export unified Phase 4 serving bundle into api/data/."
    )
    parser.add_argument(
        "--sources",
        type=str,
        default=",".join(list_source_ids()),
        help=f"Comma-separated source IDs (available: {', '.join(list_source_ids())}).",
    )
    parser.add_argument("--embed-dir", type=Path, default=DEFAULT_EMBED_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    source_ids = [s.strip() for s in args.sources.split(",") if s.strip()]
    out_npy, out_meta = export_library_bundle(
        source_ids,
        embed_dir=args.embed_dir,
        out_dir=args.out_dir,
    )
    print(
        f"Exported Phase 4 serving bundle: {out_npy} ({out_npy.stat().st_size / 1024 / 1024:.2f} MB), "
        f"{out_meta} ({out_meta.stat().st_size / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
