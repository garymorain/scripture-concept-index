"""Embed registered Gospel Library source paragraphs and all 8,541 scripture verses using gemini-embedding-001.

Saves L2-normalized float16 matrices + metadata into gitignored data/index/:
  - data/index/<src>_embeddings.npy        (N_src x D, float16)
  - data/index/<src>_embedding_meta.json   (model, dim, task_type, source_id, ordered namespaced pids)
  - data/index/verse_embeddings.npy        (N_verses x D, float16)
  - data/index/verse_embedding_meta.json   (model, dim, task_type, ordered verse keys)

Supports:
  - Interactive batched API (default) with automatic checkpointing/resuming and backoff
  - Gemini Batch Embeddings API (--batch) for high throughput, separate batch quota, and 50% lower cost
  - Legacy JTC ID cache reuse ('17:p12' -> 'jtc:17:p12')
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

from adapters.registry import get_adapters, list_source_ids

DEFAULT_JTC_CORPUS = Path("data/raw/jtc_paragraphs.jsonl")
DEFAULT_SCRIPTURE_CORPUS = Path("data/raw/scriptures.jsonl")
DEFAULT_OUT_DIR = Path("data/index")
DEFAULT_CKPT_DIR = Path("data/raw/embed_cache")

DEFAULT_MODEL = "gemini-embedding-001"
DEFAULT_DIM = 768
DEFAULT_BATCH_SIZE = 50

_TERMINAL_BATCH_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}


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
    ch = row.get("unit_id") if "unit_id" in row else row["chapter"]
    title = row.get("unit_title") if "unit_title" in row else row["chapter_title"]
    header_parts = [f"Chapter {ch}: {title}"]
    heading = (row.get("heading") or "").strip()
    if heading:
        header_parts.append(f"Topic: {heading}")
    elif row.get("section") == "notes":
        header_parts.append(f"Topic: Notes to Chapter {ch}")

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


def _load_checkpoint(
    checkpoint_path: Path,
    ids: list[str],
    dim: int,
    legacy_id_map: dict[str, str] | None = None,
) -> dict[str, list[float]]:
    raw_cached: dict[str, list[float]] = {}
    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if len(rec["vec"]) == dim:
                    raw_cached[rec["id"]] = rec["vec"]

    cached: dict[str, list[float]] = {}
    for item_id in ids:
        if item_id in raw_cached:
            cached[item_id] = raw_cached[item_id]
        elif legacy_id_map and legacy_id_map.get(item_id) in raw_cached:
            cached[item_id] = raw_cached[legacy_id_map[item_id]]
    return cached


def _state_str(state: object) -> str:
    if state is None:
        return "UNKNOWN"
    val = getattr(state, "value", None)
    if val is not None:
        return str(val)
    return str(state).split(".")[-1]


def _load_batch_registry(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_batch_registry(path: Path, data: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _submit_or_resume_batch(
    client: genai.Client,
    job_key: str,
    missing_ids: list[str],
    missing_texts: list[str],
    *,
    model: str,
    task_type: str,
    dim: int,
    ckpt_dir: Path,
    registry_path: Path,
) -> dict:
    """Submit a Gemini Batch Embeddings job (or resume an existing active job for job_key)."""
    reg = _load_batch_registry(registry_path)
    existing = reg.get(job_key)
    if existing and existing.get("job_name"):
        try:
            job = client.batches.get(name=existing["job_name"])
            st = _state_str(job.state)
            if st not in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
                print(
                    f"[{job_key}] Resuming existing batch job {existing['job_name']} (state={st})",
                    flush=True,
                )
                return existing
        except Exception as exc:
            print(f"[{job_key}] Could not resume {existing['job_name']} ({exc}); submitting fresh job.", flush=True)

    model_resource = model if model.startswith("models/") else f"models/{model}"
    in_path = ckpt_dir / f"{job_key}_batch_input.jsonl"
    in_path.parent.mkdir(parents=True, exist_ok=True)

    with in_path.open("w", encoding="utf-8") as f:
        for item_id, text in zip(missing_ids, missing_texts):
            req_obj = {
                "key": item_id,
                "request": {
                    "model": model_resource,
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                    "outputDimensionality": dim,
                },
            }
            f.write(json.dumps(req_obj, ensure_ascii=False) + "\n")

    size_mb = in_path.stat().st_size / 1024 / 1024
    print(f"[{job_key}] Uploading {len(missing_ids)} requests ({size_mb:.2f} MB) -> File API...", flush=True)
    uploaded = client.files.upload(
        file=str(in_path),
        config=types.UploadFileConfig(
            display_name=f"sci-{job_key}",
            mime_type="jsonl",
        ),
    )
    print(f"[{job_key}] Uploaded as {uploaded.name}; creating Batch Embeddings job...", flush=True)

    job = client.batches.create_embeddings(
        model=model,
        src={"file_name": uploaded.name},
        config={"display_name": f"sci-{job_key}"},
    )
    entry = {
        "job_name": job.name,
        "uploaded_file": uploaded.name,
        "count": len(missing_ids),
        "model": model,
        "dim": dim,
        "task_type": task_type,
    }
    reg[job_key] = entry
    _save_batch_registry(registry_path, reg)
    print(f"[{job_key}] Created batch job {job.name} (state={_state_str(job.state)})", flush=True)
    return entry


def _ingest_batch_result(
    client: genai.Client,
    job_key: str,
    job: types.BatchJob,
    checkpoint_path: Path,
    dim: int,
) -> int:
    """Download completed batch output JSONL and append vectors to checkpoint_path."""
    dest = job.dest
    if dest is None or not dest.file_name:
        raise RuntimeError(f"[{job_key}] Batch job succeeded but returned no dest.file_name.")

    print(f"[{job_key}] Downloading results from {dest.file_name}...", flush=True)
    raw_bytes = client.files.download(file=dest.file_name)
    if raw_bytes is None:
        raise RuntimeError(f"[{job_key}] Failed to download output file {dest.file_name}.")

    text = raw_bytes.decode("utf-8")
    written = 0
    errors = 0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("a", encoding="utf-8") as ckpt_f:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error"):
                errors += 1
                continue
            key = obj.get("key")
            resp = obj.get("response") or {}
            emb = resp.get("embedding") or {}
            vals = emb.get("values")
            if not key or not vals or len(vals) != dim:
                errors += 1
                continue
            ckpt_f.write(json.dumps({"id": key, "vec": vals}) + "\n")
            written += 1

    print(f"[{job_key}] Appended {written} embeddings to {checkpoint_path} (errors={errors}).", flush=True)
    if errors > 0:
        raise RuntimeError(f"[{job_key}] Batch output had {errors} failed/malformed items.")
    return written


def embed_texts_batched(
    client: genai.Client | None,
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
    legacy_id_map: dict[str, str] | None = None,
) -> np.ndarray:
    """Embed texts in batches with checkpointing and exponential backoff on transient errors."""
    cached = _load_checkpoint(checkpoint_path, ids, dim, legacy_id_map)
    missing_indices = [i for i, item_id in enumerate(ids) if item_id not in cached]
    if cached:
        print(f"[{label}] Loaded {len(cached)}/{len(ids)} cached embeddings from {checkpoint_path}", flush=True)

    if missing_indices:
        if client is None:
            raise RuntimeError(
                f"[{label}] Need to embed {len(missing_indices)} missing items, but GEMINI_API_KEY is not configured."
            )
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
                                f"[{label}] Quota exhausted (server requested {suggested/3600:.1f}h backoff). "
                                f"Details: {err_str[:350]}\n"
                                f"Progress is saved in {checkpoint_path} ({len(cached)}/{len(ids)} complete)."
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
                if batch_num % 10 == 0 or batch_num == total_batches:
                    print(f"[{label}] Batch {batch_num}/{total_batches} complete ({done_count}/{len(ids)})", flush=True)
                if delay > 0 and batch_num < total_batches:
                    time.sleep(delay)

    mat = np.array([cached[item_id] for item_id in ids], dtype=np.float32)
    mat = l2_normalize(mat)
    return mat


def _save_matrix_and_meta(
    out_dir: Path,
    prefix: str,
    mat: np.ndarray,
    ids: list[str],
    *,
    model: str,
    dim: int,
    task_type: str,
    source_id: str | None = None,
) -> None:
    npy_path = out_dir / f"{prefix}_embeddings.npy"
    np.save(npy_path, mat.astype(np.float16))
    meta: dict = {
        "model": model,
        "dim": dim,
        "dtype": "float16",
        "task_type": task_type,
        "normalized": True,
        "count": len(ids),
        "ids": ids,
    }
    if source_id is not None:
        meta["source_id"] = source_id
    (out_dir / f"{prefix}_embedding_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Saved {npy_path} ({npy_path.stat().st_size / 1024 / 1024:.2f} MB).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed Gospel Library source corpora and scripture verses with gemini-embedding-001."
    )
    parser.add_argument(
        "--sources",
        type=str,
        default=",".join(list_source_ids()),
        help=f"Comma-separated source IDs to embed (available: {', '.join(list_source_ids())}).",
    )
    parser.add_argument("--scriptures", type=Path, default=DEFAULT_SCRIPTURE_CORPUS)
    parser.add_argument("--skip-verses", action="store_true", help="Skip scripture verse embedding.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--delay", type=float, default=0.15)
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Use Gemini Batch Embeddings API (async, separate quota, 50%% lower cost).",
    )
    parser.add_argument("--poll-interval", type=float, default=15.0, help="Seconds between batch status polls.")
    parser.add_argument("--no-wait", action="store_true", help="Submit batch jobs and exit without waiting.")
    parser.add_argument("--force", action="store_true", help="Ignore existing checkpoints and re-embed.")
    args = parser.parse_args()

    _load_env()
    client = genai.Client() if os.environ.get("GEMINI_API_KEY") else None

    source_ids = [s.strip() for s in args.sources.split(",") if s.strip()]
    adapters = get_adapters(source_ids)
    ckpt_dir = DEFAULT_CKPT_DIR
    registry_path = ckpt_dir / "batch_jobs.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Prepare all embedding tasks (sources + optional verses)
    tasks: list[dict] = []
    for adapter in adapters:
        sid = adapter.config.id
        corpus_path = adapter.default_corpus_path
        if not corpus_path.exists():
            raise FileNotFoundError(
                f"Missing corpus JSONL for '{sid}': {corpus_path}. Parse sources first."
            )
        rows = [
            json.loads(line)
            for line in corpus_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        doc_ids = [r["pid"] for r in rows]
        doc_texts = [adapter.format_embedding_document(r) for r in rows]
        legacy_map = {r["pid"]: r["legacy_pid"] for r in rows if r.get("legacy_pid")}
        ckpt_path = ckpt_dir / f"{sid}_{args.model}_{args.dim}.jsonl"
        if args.force and ckpt_path.exists():
            ckpt_path.unlink()
        tasks.append(
            {
                "job_key": f"{sid}_{args.model}_{args.dim}",
                "label": sid.upper(),
                "prefix": sid,
                "source_id": sid,
                "ids": doc_ids,
                "texts": doc_texts,
                "task_type": "RETRIEVAL_DOCUMENT",
                "ckpt_path": ckpt_path,
                "legacy_map": legacy_map,
            }
        )

    if not args.skip_verses:
        verse_rows = [
            json.loads(line)
            for line in args.scriptures.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        verse_pairs = format_verse_queries(verse_rows)
        verse_ids = [k for k, _ in verse_pairs]
        verse_texts = [t for _, t in verse_pairs]
        verse_ckpt = ckpt_dir / f"verses_{args.model}_{args.dim}.jsonl"
        if args.force and verse_ckpt.exists():
            verse_ckpt.unlink()
        tasks.append(
            {
                "job_key": f"verses_{args.model}_{args.dim}",
                "label": "Verses",
                "prefix": "verse",
                "source_id": None,
                "ids": verse_ids,
                "texts": verse_texts,
                "task_type": "RETRIEVAL_QUERY",
                "ckpt_path": verse_ckpt,
                "legacy_map": None,
            }
        )

    if not args.batch:
        for t in tasks:
            print(
                f"Embedding {len(t['ids'])} {t['label']} items "
                f"({args.model}, dim={args.dim}, {t['task_type']})...",
                flush=True,
            )
            mat = embed_texts_batched(
                client,
                t["ids"],
                t["texts"],
                model=args.model,
                task_type=t["task_type"],
                dim=args.dim,
                batch_size=args.batch_size,
                checkpoint_path=t["ckpt_path"],
                delay=args.delay,
                label=t["label"],
                legacy_id_map=t["legacy_map"],
            )
            _save_matrix_and_meta(
                args.out_dir,
                t["prefix"],
                mat,
                t["ids"],
                model=args.model,
                dim=args.dim,
                task_type=t["task_type"],
                source_id=t["source_id"],
            )
        return

    # --- Gemini Batch Embeddings API mode ---
    pending: dict[str, tuple[dict, dict]] = {}
    for t in tasks:
        cached = _load_checkpoint(t["ckpt_path"], t["ids"], args.dim, t["legacy_map"])
        missing_idx = [i for i, item_id in enumerate(t["ids"]) if item_id not in cached]
        print(f"[{t['label']}] Cached {len(cached)}/{len(t['ids'])} ({len(missing_idx)} remaining).", flush=True)
        if not missing_idx:
            mat = l2_normalize(np.array([cached[i] for i in t["ids"]], dtype=np.float32))
            _save_matrix_and_meta(
                args.out_dir,
                t["prefix"],
                mat,
                t["ids"],
                model=args.model,
                dim=args.dim,
                task_type=t["task_type"],
                source_id=t["source_id"],
            )
            continue

        if client is None:
            raise RuntimeError("GEMINI_API_KEY is required to submit Batch Embeddings jobs.")

        entry = _submit_or_resume_batch(
            client,
            t["job_key"],
            [t["ids"][i] for i in missing_idx],
            [t["texts"][i] for i in missing_idx],
            model=args.model,
            task_type=t["task_type"],
            dim=args.dim,
            ckpt_dir=ckpt_dir,
            registry_path=registry_path,
        )
        pending[t["job_key"]] = (t, entry)

    if not pending:
        print("All requested embeddings are complete.")
        return

    if args.no_wait:
        print(f"Submitted {len(pending)} batch job(s). Re-run with --batch to poll and collect results.")
        return

    assert client is not None
    print(f"Polling {len(pending)} batch job(s) every {args.poll_interval:.0f}s...", flush=True)
    while pending:
        for job_key in list(pending.keys()):
            t, entry = pending[job_key]
            job = client.batches.get(name=entry["job_name"])
            st = _state_str(job.state)
            if st not in _TERMINAL_BATCH_STATES:
                print(f"  [{t['label']}] {entry['job_name']}: {st}", flush=True)
                continue

            reg = _load_batch_registry(registry_path)
            if st == "JOB_STATE_SUCCEEDED":
                _ingest_batch_result(client, job_key, job, t["ckpt_path"], args.dim)
                reg.pop(job_key, None)
                _save_batch_registry(registry_path, reg)

                cached = _load_checkpoint(t["ckpt_path"], t["ids"], args.dim, t["legacy_map"])
                missing_after = [i for i in t["ids"] if i not in cached]
                if missing_after:
                    raise RuntimeError(
                        f"[{t['label']}] Still missing {len(missing_after)} embeddings after batch completion."
                    )
                mat = l2_normalize(np.array([cached[i] for i in t["ids"]], dtype=np.float32))
                _save_matrix_and_meta(
                    args.out_dir,
                    t["prefix"],
                    mat,
                    t["ids"],
                    model=args.model,
                    dim=args.dim,
                    task_type=t["task_type"],
                    source_id=t["source_id"],
                )
                pending.pop(job_key)
            else:
                reg.pop(job_key, None)
                _save_batch_registry(registry_path, reg)
                raise RuntimeError(
                    f"[{t['label']}] Batch job {entry['job_name']} ended in state {st}: {job.error}"
                )

        if pending:
            time.sleep(args.poll_interval)


if __name__ == "__main__":
    main()
