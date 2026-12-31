# Scripture Concept Index

Personal study tool mapping New Testament Gospel verses (and, in later phases, arbitrary phrases from any Bible translation or General Conference talk) to chapters and paragraphs in *Jesus the Christ* with direct `churchofjesuschrist.org` paragraph deep links (`?lang=eng&id=pN#pN`).

## Phase 1 — Static Regex Index (Complete)

- **Coverage:** 3,554 / 3,888 verses (**91.4%**) across the four KJV Gospels (3,445 / 3,779 = 91.2%) plus **3 Nephi 12–14** (109 / 109 = **100.0%**) directly indexed across 42 chapters of *Jesus the Christ*.
- **Accuracy (`eval/golden_set.json`, Phase 1 subset):** 100.0% Recall@3, >0.92 MRR, 100.0% abstention accuracy.
- **Index bundle:** `data/index/jtc_index.json` (zero backend).

## Quick Start

```bash
# 1. Fetch & cache Jesus the Christ HTML into data/raw/jtc_html/ (gitignored)
.venv/bin/python src/fetch_jtc.py

# 2. Parse chapters and build data/index/jtc_index.json (+ Phase 2 corpus JSONL)
.venv/bin/python src/build_index.py

# 3. Verify schema, verse bounds, and every pN paragraph anchor
.venv/bin/python src/verify_index.py
# Optional live HTTP check against churchofjesuschrist.org:
.venv/bin/python src/verify_index.py --live-sample 10

# 4. Run unit tests & golden set evaluation
.venv/bin/pytest -v
.venv/bin/python eval/evaluate.py --max-phase 1
```

## Lookup via CLI or Web UI

```bash
# CLI lookup (single verse, range, chapter, or Gospel Library share snippet)
.venv/bin/python src/lookup.py "Matthew 5:3-12"
.venv/bin/python src/lookup.py "John 3:16"
.venv/bin/python src/lookup.py "Luke 15"

# Standalone HTML/JS web UI (works on Mac, Windows, and Pixel browser/PWA)
.venv/bin/python -m http.server 8000
# Then open http://localhost:8000/web/
```
