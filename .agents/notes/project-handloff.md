# Scripture Concept Index — Project Handoff

## Goal
Build a personal study tool that maps highlighted scripture verses (or arbitrary phrases from any Bible translation or General Conference talk) to the chapters and paragraphs where those concepts are explained in *Jesus the Christ* and, eventually, other Gospel Library sources.

## Core Design Principles
- **Personal-first:** Built primarily for my own study workflow (Pixel 10 Pro + Mac Studio + Windows Lenovo laptop).
- **Deep links over redistributed text:** Always point back to official `churchofjesuschrist.org/study/...` URLs with paragraph anchors (`?lang=eng&id=pN#pN`). Only *Jesus the Christ* (1915, public domain) may be stored/parsed freely; modern Church manuals and talks must store only embeddings, brief metadata, and deep links.
- **Hybrid retrieval:** Combine exact/range scripture citation matching (regex) with semantic vector similarity (embeddings + cosine similarity).
- **Trust & AI guardrails:** Align with General Handbook 38.8.47 — act as a retrieval librarian rather than generating doctrinal commentary, label exact vs. conceptual matches, and use a minimum confidence threshold to abstain rather than force a bad match.

## Phased Roadmap
1. **Phase 1 — Weekend MVP (Static Regex Index):**
   - Parse public-domain *Jesus the Christ* by chapter and paragraph anchor (`pN`).
   - Extract and expand New Testament Gospel references (`Matt.`, `Mark`, `Luke`, `John`).
   - Export a compact `jtc_index.json` for fast lookup (standalone HTML/JS page or Android `ACTION_SEND` share-sheet app).
2. **Phase 2 — Static Hybrid Concept Index:**
   - Chunk *Jesus the Christ* paragraphs with a synthetic metadata header (`Chapter | Verses | Topics`).
   - Embed both *Jesus the Christ* chunks and all 3,779 KJV Gospel verses once on Mac Studio.
   - Export top 3–5 hybrid matches per verse into `jtc_index.json` (still zero backend).
3. **Phase 3 — Live Vector Search:**
   - Lightweight serverless Python endpoint (e.g., FastAPI + in-memory NumPy cosine similarity) with quantized `float16` vectors.
   - Supports arbitrary phrases, multi-verse highlights, plain-English questions, and non-KJV translations (e.g., NIV, ESV).
4. **Phase 4 — Cross-Source Library:**
   - Modular ingestion adapters for the *New Testament Student Manual*, other manuals, and General Conference talks.
   - Unified vector matrix with source filter chips and an optional "exclude current source" parameter.

## Accuracy & Testing Strategy
- Build a golden test set (`eval/golden_set.json`) of 50–100 queries spanning direct citations, cross-Gospel parallel citations, NIV/modern phrasing, and out-of-scope negative queries.
- Track **Recall@3** (target >85–90%), **MRR** (target >0.75), and **abstention accuracy** (target >80%).
- Include an automated link/anchor sanity check before publishing index updates.

## Next Step
Start Phase 1: create the Python parser to chunk *Jesus the Christ*, extract Gospel references, and output `data/index/jtc_index.json`.
