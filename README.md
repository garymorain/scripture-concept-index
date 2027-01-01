# Scripture Concept Index

Personal study tool mapping scripture verses (**all 27 New Testament books**, **3 Nephi 11–30**, and **Joseph Smith—Matthew 1**), modern Bible translations (NIV/ESV), and plain-English questions to chapters and paragraphs across ***Jesus the Christ*** and the ***New Testament Student Manual*** with direct `churchofjesuschrist.org` paragraph deep links (`?lang=eng&id=pN#pN`, ranges `p1-p2`, and multi-paragraph highlights `p19%2Cp21-p23`).

## Status — Phases 1–4a Complete

- **Phase 4a (Multi-Source Cross-Library — Schema `v4.0`, Modular Adapters):**
  - **Modular source adapters (`src/adapters/`):** Unified `SourceAdapter` interface powering `jtc` (*Jesus the Christ*, 42 chapters, 1,626 paragraphs) and `ntsm` (*New Testament Student Manual*, 56 chapters, 4,077 paragraphs), ready for future manuals and General Conference talks.
  - **Copyright guardrails:** Only public-domain sources (*Jesus the Christ*, 1915, `redistributable_text: true`) export brief preview snippets. Modern Church manuals (`redistributable_text: false`) store **only embeddings, structural metadata (titles/headings/citations), and official Gospel Library deep links** — verified automatically by `src/verify_index.py` and unit tests.
  - **Coverage (8,541 supported verses across 281 chapters):** **96.8% total hybrid coverage** (**8,264 / 8,541** verses; 7,674 exact + 590 conceptual-only) across **4,989** indexed passages (`jtc`: 5,164 verses; `ntsm`: 8,033 verses).
    - Gospels: **Matt 100.0%**, **Mark 100.0%**, **Luke 99.7%**, **John 100.0%**
    - Acts–Revelation highlights: **Acts 98.5%**, **Rom 94.9%**, **1 Cor 94.5%**, **2 Cor 94.6%**, **Gal 99.3%**, **Heb 99.0%**, **2 Pet 100.0%**, **Rev 97.3%**
    - Restoration parallels: **3 Nephi 11–30 95.3%**, **JS—M 1 100.0%**
  - **Static PWA bundle:** `data/index/library_index.json` (~5.51 MB uncompressed, **~513 KB gzipped**; 500 ms network-first cache check + full offline fallback) with dynamic source filter chips.
- **Unified Live Semantic Search — Google Cloud Run Function (`api/main.py`):**
  - **Local-first routing:** All supported scripture references always resolve locally (0 ms, \$0, works offline). Free-text queries (NIV/ESV quotes, plain-English questions) call the Cloud Run Function holding all **5,703** embeddings (`1,626` JTC + `4,077` NTSM, `8.35 MB` `float16`) in memory (`min_score = 0.62`, strict CORS, per-IP rate limiting, optional `X-Study-Token`).
  - Supports `sources` allowlist, `exclude_sources` denylist, and `exclude_unit` filtering.
- **Accuracy (`eval/golden_set.json`):**
  - **Phases 1–3 JTC baseline (95 queries):** **100.0% Recall@3** (79/79), **0.973 MRR**, **100.0% abstention** (16/16).
  - **Phase 4 multi-source (104 queries):** **100.0% Recall@3** (90/90), **0.976 MRR**, **100.0% abstention** (14/14).

## Quick Start

```bash
# 1. Fetch & parse registered sources + all 281 scripture chapters (gitignored data/raw/)
.venv/bin/python src/fetch_source.py --sources jtc,ntsm
.venv/bin/python src/fetch_scriptures.py
.venv/bin/python src/parse_scriptures.py

# 2. Embed source paragraphs & 8,541 verses with gemini-embedding-001 (needs GEMINI_API_KEY)
#    Use --batch for Gemini Batch Embeddings API (high throughput, separate quota, 50% lower cost)
.venv/bin/python src/embed_corpus.py --sources jtc,ntsm --batch

# 3. Build Schema v4.0 static hybrid index + unified Cloud Run serving bundle (api/data/)
.venv/bin/python src/build_index.py
.venv/bin/python src/export_serving_bundle.py

# 4. Verify integrity, copyright guardrails, anchors, tests, & golden evaluation
.venv/bin/python src/verify_index.py
.venv/bin/pytest -v
.venv/bin/python eval/evaluate.py --max-phase 4
```

## Run Locally (PWA + Unified Cloud Run Function)

```bash
# Terminal 1: Local Cloud Run Function on http://127.0.0.1:8080
.venv/bin/functions-framework --source api/main.py --target search --host 127.0.0.1 --port 8080

# Terminal 2: Static PWA on http://127.0.0.1:8421/ (auto-connects to localhost:8080)
.venv/bin/python -m http.server 8421 --bind 127.0.0.1

# CLI lookups (supports --source, --exclude-source, and --semantic live fallback)
.venv/bin/python src/lookup.py "Matthew 5:3"
.venv/bin/python src/lookup.py "Acts 2:38"
.venv/bin/python src/lookup.py "Matthew 5:3" --exclude-source jtc
.venv/bin/python src/lookup.py --semantic "Why did Jesus speak in parables to the crowds?"
```

## Deploy to Google Cloud Run Functions

```bash
# 1. Ensure api/data/ unified serving bundle (library_embeddings.npy + library_metadata.json) is fresh
.venv/bin/python src/export_serving_bundle.py

# 2. Deploy Cloud Run Function (Gen 2) from api/ (no local Docker required)
gcloud run deploy jtc-semantic-search \
  --source api \
  --function search \
  --base-image python313 \
  --region us-central1 \
  --memory 512Mi \
  --min-instances 0 \
  --max-instances 3 \
  --allow-unauthenticated \
  --set-env-vars "^|^ALLOWED_ORIGINS=https://jtc.garymorain.com,https://garymorain.github.io" \
  --set-secrets GEMINI_API_KEY=GEMINI_API_KEY:latest
```

Then paste the deployed `https://jtc-semantic-search-....run.app` URL into `DEFAULT_SEMANTIC_API_URL` in `index.html` (or configure it via the **Advanced** link in the web UI footer).
