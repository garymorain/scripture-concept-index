"""Embed Jesus the Christ paragraphs and all 4,363 scripture verses using gemini-embedding-001.

Saves L2-normalized float16 matrices + metadata into gitignored data/index/:
  - data/index/jtc_embeddings.npy        (N_jtc x D, float16)
  - data/index/jtc_embedding_meta.json   (model, dim, task_type, ordered pids)
  - data/index/verse_embeddings.npy      (N_verses x D, float16)
  - data/index/verse_embedding_meta.json (model, dim, task_type, ordered verse keys)

Supports automatic checkpointing/resuming and polite rate-limit backoff.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

DEFAULT_JTC_CORPUS = Path("data/raw/jtc_paragraphs.jsonl")
DEFAULT_SCRIPTURE_CORPUS = Path("data/raw/scriptures.jsonl")
DEFAULT_OUT_DIR = Path("data/index")

DEFAULT_MODEL = "gemini-embedding-001"
DEFAULT_DIM = 768
DEFAULT_BATCH_SIZE = 50


def _parse_retry_delay(err_str: str) -> float | None:
    """Extract server-suggested retry delay seconds from a Gemini 429 error string."""
    m = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", err_str)
    if m2:
        return float(m2.group(1))
    return None


def _load_env() -> None:
    """Load GEMINI_API_KEY from project .env or ~/.env if not already in environment."""
    if not os.environ.get("GEMINI_API_KEY"):
        load_dotenv(Path(".env"), override=True)
    if not os.environ.get("GEMINI_API_KEY"):
        load_dotenv(Path.home() / ".env", override=True)


def compress_verse_refs(cited_verses: list[str], cited_chapters: list[str], max_groups: int = 12) -> str:
    """Compress expanded verse keys like ['Matt 5:3', 'Matt 5:4', 'Matt 5:5'] into 'Matt 5:3-5'."""
    by_book_ch: dict[tuple[str, int], list[int]] = defaultdict(list)
    for vk in cited_verses:
        parts = vk.rsplit(" ", 1)
        if len(parts) != 2 or ":" not in parts[1]:
            continue
        book = parts[0]
        ch_s, v_s = parts[1].split(":", 1)
        if ch_s.isdigit() and v_s.isdigit():
            by_book_ch[(book, int(ch_s))].append(int(v_s))

    groups: list[str] = []
    for (book, ch), vs in by_book_ch.items():
        vs_sorted = sorted(set(vs))
        ranges: list[str] = []
        start = prev = vs_sorted[0]
        for v in vs_sorted[1:]:
            if v == prev + 1:
                prev = v
            else:
                ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
                start = prev = v
        ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
        groups.append(f"{book} {ch}:{','.join(ranges)}")

    for ck in cited_chapters:
        if ck not in groups:
            groups.append(ck)

    if len(groups) > max_groups:
        groups = groups[:max_groups] + [f"+{len(groups) - max_groups} more"]
    return "; ".join(groups)


def format_jtc_document(row: dict) -> str:
    """Build synthetic metadata header + paragraph text for RETRIEVAL_DOCUMENT embedding."""
    header_parts = [f"Chapter {row['chapter']}: {row['chapter_title']}"]
    heading = (row.get("heading") or "").strip()
    if heading:
        header_parts.append(f"Topic: {heading}")
    elif row.get("section") == "notes":
        header_parts.append(f"Topic: Notes to Chapter {row['chapter']}")

    refs = compress_verse_refs(
        row.get("cited_verses") or [],
        row.get("cited_chapters") or [],
    )
    if refs:
        header_parts.append(f"Verses: {refs}")

    header = " | ".join(header_parts)
    return f"{header}\n{row['text']}"


def format_verse_queries(rows: list[dict]) -> list[tuple[str, str]]:
    """Build contextual verse query strings (target verse + immediate neighbor context)."""
    # Group by (book, chapter) so neighbors never cross chapter boundaries
    by_ch: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        by_ch[(r["book"], r["chapter"])].append(r)

    neighbor_map: dict[str, tuple[str, str]] = {}
    for ch_rows in by_ch.values():
        ch_rows.sort(key=lambda x: x["verse"])
        for i, r in enumerate(ch_rows):
            prev_txt = ch_rows[i - 1]["text"] if i > 0 else ""
            next_txt = ch_rows[i + 1]["text"] if i + 1 < len(ch_rows) else ""
            neighbor_map[r["key"]] = (prev_txt, next_txt)

    out: list[tuple[str, str]] = []
    for r in rows:
        key = r["key"]
        prev_txt, next_txt = neighbor_map[key]
        ctx_parts = [p for p in (prev_txt, next_txt) if p]
        base = f"{r['book_full']} {r['chapter']}:{r['verse']}: {r['text']}"
        if ctx_parts:
            text = f"{base}\n(Context: {' | '.join(ctx_parts)})"
        else:
            text = base
        out.append((key, text))
    return out


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 array (required for gemini-embedding-001 dim < 3072)."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def embed_texts_batched(
    client: genai.Client,
    ids: list[str],
    texts: list[str],
    *,
    model: str,
    task_type: str,
    dim: int,
    batch_size: int,
    checkpoint_path: Path,
    delay: float = 0.2,
    label: str = "items",
) -> np.ndarray:
    """Embed texts in batches with checkpointing and exponential backoff on transient errors."""
    cached: dict[str, list[float]] = {}
    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if len(rec["vec"]) == dim:
                    cached[rec["id"]] = rec["vec"]

    missing_indices = [i for i, item_id in enumerate(ids) if item_id not in cached]
    if cached:
        print(f"[{label}] Loaded {len(cached)}/{len(ids)} cached embeddings from {checkpoint_path}")

    if missing_indices:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint_path.open("a", encoding="utf-8") as ckpt_f:
            total_batches = (len(missing_indices) + batch_size - 1) // batch_size
            for b_idx in range(0, len(missing_indices), batch_size):
                batch_pos = missing_indices[b_idx : b_idx + batch_size]
                batch_ids = [ids[i] for i in batch_pos]
                batch_texts = [texts[i] for i in batch_pos]

                resp = None
                for attempt in range(10):
                    try:
                        resp = client.models.embed_content(
                            model=model,
                            contents=batch_texts,
                            config=types.EmbedContentConfig(
                                task_type=task_type,
                                output_dimensionality=dim,
                            ),
                        )
                        break
                    except Exception as exc:
                        err_str = str(exc)
                        suggested = _parse_retry_delay(err_str)
                        if suggested is not None and suggested > 300:
                            raise SystemExit(
                                f"[{label}] Daily quota exhausted (server requested {suggested/3600:.1f}h backoff). "
                                f"Progress is saved in {checkpoint_path} ({len(cached)}/{len(ids)} complete). "
                                "Enable Paid Tier billing in Google AI Studio (~$0.08 total) or re-run after quota resets."
                            )
                        if suggested is not None:
                            wait_s = suggested + 2.0
                        elif "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                            wait_s = min(65.0, 20.0 * (attempt + 1))
                        else:
                            wait_s = min(60.0, (2.0 ** attempt) * 2.0)
                        if attempt == 9:
                            raise
                        print(
                            f"[{label}] Batch {b_idx // batch_size + 1}/{total_batches} "
                            f"429/transient ({type(exc).__name__}); sleeping {wait_s:.1f}s...",
                            flush=True,
                        )
                        time.sleep(wait_s)

                assert resp is not None and resp.embeddings is not None
                if len(resp.embeddings) != len(batch_ids):
                    raise RuntimeError(
                        f"Expected {len(batch_ids)} embeddings, got {len(resp.embeddings)}"
                    )

                for item_id, emb in zip(batch_ids, resp.embeddings):
                    vec = list(emb.values)
                    cached[item_id] = vec
                    ckpt_f.write(json.dumps({"id": item_id, "vec": vec}) + "\n")
                ckpt_f.flush()

                done_count = len(cached)
                batch_num = b_idx // batch_size + 1
                if batch_num % 5 == 0 or batch_num == total_batches:
                    print(f"[{label}] Batch {batch_num}/{total_batches} complete ({done_count}/{len(ids)})", flush=True)
                if delay > 0 and batch_num < total_batches:
                    time.sleep(delay)

    mat = np.array([cached[item_id] for item_id in ids], dtype=np.float32)
    mat = l2_normalize(mat)
    return mat


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed Jesus the Christ paragraphs and scripture verses with gemini-embedding-001."
    )
    parser.add_argument("--jtc-corpus", type=Path, default=DEFAULT_JTC_CORPUS)
    parser.add_argument("--scriptures", type=Path, default=DEFAULT_SCRIPTURE_CORPUS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--delay", type=float, default=0.25)
    parser.add_argument("--force", action="store_true", help="Ignore existing checkpoints and re-embed.")
    args = parser.parse_args()

    _load_env()
    if not os.environ.get("GEMINI_API_KEY"):
        print(
            "ERROR: GEMINI_API_KEY is not set in environment, .env, or ~/.env.",
            file=sys.stderr,
        )
        sys.exit(1)

    jtc_rows = [json.loads(line) for line in args.jtc_corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    verse_rows = [json.loads(line) for line in args.scriptures.read_text(encoding="utf-8").splitlines() if line.strip()]

    jtc_ids = [r["pid"] for r in jtc_rows]
    jtc_texts = [format_jtc_document(r) for r in jtc_rows]

    verse_pairs = format_verse_queries(verse_rows)
    verse_ids = [k for k, _ in verse_pairs]
    verse_texts = [t for _, t in verse_pairs]

    ckpt_dir = Path("data/raw/embed_cache")
    jtc_ckpt = ckpt_dir / f"jtc_{args.model}_{args.dim}.jsonl"
    verse_ckpt = ckpt_dir / f"verses_{args.model}_{args.dim}.jsonl"
    if args.force:
        for p in (jtc_ckpt, verse_ckpt):
            if p.exists():
                p.unlink()

    client = genai.Client()

    print(f"Embedding {len(jtc_ids)} Jesus the Christ paragraphs ({args.model}, dim={args.dim}, RETRIEVAL_DOCUMENT)...")
    jtc_mat = embed_texts_batched(
        client,
        jtc_ids,
        jtc_texts,
        model=args.model,
        task_type="RETRIEVAL_DOCUMENT",
        dim=args.dim,
        batch_size=args.batch_size,
        checkpoint_path=jtc_ckpt,
        delay=args.delay,
        label="JTC",
    )

    print(f"Embedding {len(verse_ids)} scripture verses ({args.model}, dim={args.dim}, RETRIEVAL_QUERY)...")
    verse_mat = embed_texts_batched(
        client,
        verse_ids,
        verse_texts,
        model=args.model,
        task_type="RETRIEVAL_QUERY",
        dim=args.dim,
        batch_size=args.batch_size,
        checkpoint_path=verse_ckpt,
        delay=args.delay,
        label="Verses",
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jtc_npy = args.out_dir / "jtc_embeddings.npy"
    verse_npy = args.out_dir / "verse_embeddings.npy"
    np.save(jtc_npy, jtc_mat.astype(np.float16))
    np.save(verse_npy, verse_mat.astype(np.float16))

    jtc_meta = {
        "model": args.model,
        "dim": args.dim,
        "dtype": "float16",
        "task_type": "RETRIEVAL_DOCUMENT",
        "normalized": True,
        "count": len(jtc_ids),
        "ids": jtc_ids,
    }
    verse_meta = {
        "model": args.model,
        "dim": args.dim,
        "dtype": "float16",
        "task_type": "RETRIEVAL_QUERY",
        "normalized": True,
        "count": len(verse_ids),
        "ids": verse_ids,
    }
    (args.out_dir / "jtc_embedding_meta.json").write_text(
        json.dumps(jtc_meta, indent=2), encoding="utf-8"
    )
    (args.out_dir / "verse_embedding_meta.json").write_text(
        json.dumps(verse_meta, indent=2), encoding="utf-8"
    )

    print(
        f"Saved {jtc_npy} ({jtc_npy.stat().st_size / 1024 / 1024:.2f} MB) and "
        f"{verse_npy} ({verse_npy.stat().st_size / 1024 / 1024:.2f} MB)."
    )


if __name__ == "__main__":
    main()
