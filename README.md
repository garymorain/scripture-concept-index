# Scripture Concept Index

Personal study tool mapping scripture verses (four KJV Gospels, **3 Nephi 11–30**, and **Joseph Smith—Matthew 1**), modern Bible translations (NIV/ESV), and plain-English questions to chapters and paragraphs in *Jesus the Christ* with direct `churchofjesuschrist.org` paragraph deep links (`?lang=eng&id=pN#pN`, ranges `p1-p2`, and multi-paragraph highlights `p19%2Cp21-p23`).

## Status — Phases 1–3 Complete

- **Phase 1 & 2 (Static Hybrid Index — Zero Backend, Offline-Ready PWA):**
  - Combines exact regex/href citations with `gemini-embedding-001` (`768`-dim, L2-normalized) semantic similarity using unified hybrid score re-ranking (`min_score = 0.685`) and close-paragraph passage clustering.
  - **Coverage (4,363 supported verses):** **98.2% hybrid coverage** (4,286 / 4,363 verses; Matt 98.6%, Mark 99.9%, Luke 98.3%, John 99.1%, 3 Nephi 11–30 93.8%, JS—M 1 100.0%) across **1,218** *Jesus the Christ* paragraphs.
  - **Bundle size:** `data/index/jtc_index.json` (~1.60 MB uncompressed, **~207 KB gzipped**; 500 ms network-first cache check + offline fallback).
- **Phase 3 (Live Semantic Search — Google Cloud Run Function):**
  - **Local-first routing:** All supported scripture references always resolve locally (0 ms, \$0, works offline). Free-text queries (NIV/ESV quotes, plain-English questions, talks) call the lightweight Python Cloud Run Function (`api/main.py`) holding all **1,626** *Jesus the Christ* embeddings (`2.38 MB` `float16`) in memory (`min_score = 0.62`, strict CORS, per-IP rate limiting, optional `X-Study-Token`).
  - **Accuracy (`eval/golden_set.json`, Phases 1–3, 95 queries):** **100.0% Recall@3** (79/79), **0.973 MRR**, **100.0% abstention accuracy** (16/16).

## Quick Start

```bash
# 1. Fetch & parse Jesus the Christ + 110 scripture chapters (gitignored data/raw/)
.venv/bin/python src/fetch_jtc.py
.venv/bin/python src/fetch_scriptures.py
.venv/bin/python src/parse_scriptures.py

# 2. Embed 1,626 JTC paragraphs & 4,363 verses with gemini-embedding-001 (needs GEMINI_API_KEY)
.venv/bin/python src/embed_corpus.py

# 3. Build Phase 2 static hybrid index + Phase 3 Cloud Run serving bundle (api/data/)
.venv/bin/python src/build_index.py
.venv/bin/python src/export_phase3_bundle.py

# 4. Verify integrity, run tests, & evaluate Phases 1–3 golden set
.venv/bin/python src/verify_index.py
.venv/bin/pytest -v
.venv/bin/python eval/evaluate.py --max-phase 3
```

## Run Locally (PWA + Phase 3 Cloud Run Function)

```bash
# Terminal 1: Local Cloud Run Function on http://127.0.0.1:8080
.venv/bin/functions-framework --source api/main.py --target search --host 127.0.0.1 --port 8080

# Terminal 2: Static PWA on http://127.0.0.1:8421/ (auto-connects to localhost:8080)
.venv/bin/python -m http.server 8421 --bind 127.0.0.1

# CLI lookup (add --semantic for live Phase 3 free-text fallback)
.venv/bin/python src/lookup.py "Mark 9:5"
.venv/bin/python src/lookup.py --semantic "Why did Jesus speak in parables to the crowds?"
```

## Deploy Phase 3 to Google Cloud Run Functions

```bash
# 1. Ensure api/data/ bundle is freshly exported
.venv/bin/python src/export_phase3_bundle.py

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
  --set-env-vars ALLOWED_ORIGINS=https://jtc.garymorain.com,https://garymorain.github.io \
  --set-secrets GEMINI_API_KEY=GEMINI_API_KEY:latest
```

Then paste the deployed `https://jtc-semantic-search-....run.app` URL into `DEFAULT_SEMANTIC_API_URL` in `index.html` (or configure it via the **Advanced** link in the web UI footer).
