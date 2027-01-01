# Scripture Concept Index

Personal study tool mapping scripture verses (four KJV Gospels, **3 Nephi 11–30**, and **Joseph Smith—Matthew 1**—and, in Phase 3, arbitrary phrases from any Bible translation or General Conference talk) to chapters and paragraphs in *Jesus the Christ* with direct `churchofjesuschrist.org` paragraph deep links (`?lang=eng&id=pN#pN`).

## Phase 2 — Static Hybrid Concept Index (Complete)

- **Hybrid Retrieval:** Combines Phase 1 exact regex/href citations with Phase 2 `gemini-embedding-001` (`768`-dim, L2-normalized, `RETRIEVAL_DOCUMENT` vs. `RETRIEVAL_QUERY`) semantic similarity using unified hybrid score re-ranking and a calibrated `0.685` confidence threshold.
- **Coverage (4,363 supported verses):** **98.2% hybrid coverage** (4,286 / 4,363 verses; 86.0% exact + 12.2% conceptual-only, with 77 weakest/unrelated verses cleanly abstaining) across **1,218** *Jesus the Christ* paragraphs (42 chapters):
  - Gospels: Matt 98.6%, Mark 99.9%, Luke 98.3%, John 99.1%
  - 3 Nephi 11–30: 93.8% (up from 57.8% exact)
  - Joseph Smith—Matthew 1: 100.0% (up from 5.5% exact)
- **Accuracy (`eval/golden_set.json`, Phase ≤ 2, 78 queries):** **100.0% Recall@3** (67/67), **0.968 MRR**, **100.0% abstention accuracy** (11/11).
- **Index bundle:** `data/index/jtc_index.json` (~1.60 MB uncompressed, ~207 KB gzipped; zero backend, network-first offline-capable PWA with 500 ms cache fallback).

## Quick Start

```bash
# 1. Fetch & cache Jesus the Christ HTML + 110 scripture chapters into data/raw/ (gitignored)
.venv/bin/python src/fetch_jtc.py
.venv/bin/python src/fetch_scriptures.py
.venv/bin/python src/parse_scriptures.py

# 2. Embed all 1,626 JTC paragraphs & 4,363 verses with gemini-embedding-001 (requires GEMINI_API_KEY in .env or ~/.env)
.venv/bin/python src/embed_corpus.py

# 3. Build hybrid data/index/jtc_index.json (pass --phase1-only for exact-only mode)
.venv/bin/python src/build_index.py

# 4. Verify schema, verse bounds, conceptual scores, and every pN paragraph anchor
.venv/bin/python src/verify_index.py
# Optional live HTTP check against churchofjesuschrist.org:
.venv/bin/python src/verify_index.py --live-sample 10

# 5. Run unit tests, threshold calibration, & golden set evaluation
.venv/bin/pytest -v
.venv/bin/python eval/evaluate.py --max-phase 2
.venv/bin/python eval/calibrate_phase2.py
```

## Lookup via CLI or Web UI

```bash
# CLI lookup (single verse, range, chapter, or Gospel Library share snippet)
.venv/bin/python src/lookup.py "Matthew 5:3-12"
.venv/bin/python src/lookup.py "Matt 27:12"            # Unindexed in Phase 1 -> conceptual matches
.venv/bin/python src/lookup.py "John 3:16" --match-type conceptual
.venv/bin/python src/lookup.py "JS-M 1:13"

# Standalone HTML/JS web UI / installable PWA (works on Mac, Windows, and Pixel)
.venv/bin/python -m http.server 8000
# Then open http://localhost:8000/web/
```
