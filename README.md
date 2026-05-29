# antm-knowledgebase

Self-hosted vector knowledge base over [wellspringquestions.com](https://www.wellspringquestions.com/).
Mirrors the site, embeds chunks via local Ollama, stores them in Qdrant, and answers natural-language
questions with grounded, cited answers.

## Stack

- **Scrape:** `wget` mirror → `data/site/`
- **Embed:** `nomic-embed-text` on Ollama (`192.168.50.46:11435`)
- **LLM:** `qwen2.5:7b` on Ollama (`192.168.50.46:11434`)
- **Vector DB:** Qdrant in local Docker (`localhost:6333`)
- **Retrieval:** hybrid — dense (Ollama) + BM25 sparse, fused with Reciprocal Rank Fusion
- **Interface:** Python CLI (`src.ingest`, `src.query`) + web search UI (`src.web`, FastAPI)

## Quickstart

```bash
# 1. Config
cp .env.example .env
# edit .env if your Ollama hosts/models differ

# 2. Start Qdrant
docker compose up -d qdrant

# 3. Mirror the site (runs on host; needs wget installed)
bash scripts/scrape.sh

# 4. Ingest into Qdrant
docker compose run --rm app python -m src.ingest

# 5. Ask questions
docker compose run --rm app python -m src.query "When was Wellspring Church founded?"
```

## Web UI

A minimal natural-language search page (single search bar, line-art book-flip
loader, answer + cited source links). Reuses the same retrieval + answer pipeline
as the CLI.

```bash
# Build (picks up fastapi/uvicorn) and start the web service
docker compose build web
docker compose up web

# Open the UI
open http://localhost:8000
```

Searches all sources. The first build after adding the UI is required so the
image installs `fastapi`/`uvicorn`.

## Re-ingest

`src.ingest` deduplicates by chunk content hash. Re-running after a fresh `scripts/scrape.sh`
will only embed chunks whose text changed.

## Newsletters (Sword and Trowel)

Second source: scanned newsletter PDFs in `sword-and-trowel/`, named
`{season}-YYYY.pdf` (e.g. `winter-2013.pdf`). OCR runs on the host (Apple
Vision, macOS-only); ingest runs in the container into the same `wellspring`
collection, tagged `source=newsletter`.

```bash
# 0. One-time host setup
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'

# 1. OCR PDFs -> cached per-page text (host; needs macOS + swiftc)
.venv/bin/python -m scripts.ocr_newsletters

# 2. Ingest cached text into Qdrant (container)
docker compose run --rm app python -m src.ingest_newsletters

# 3. Query as usual — answers now cite newsletter issues + pages
docker compose run --rm app python -m src.query "What did the Winter 2013 issue say?"

# Restrict retrieval to one source when the question targets it (avoids the
# larger site corpus crowding out newsletter chunks):
docker compose run --rm app python -m src.query --source newsletter \
  "Summarize the Winter 2013 newsletter."
```

`--source` accepts `site` or `newsletter` (default: search both). A `site`
filter also matches points ingested before the `source` field existed.

Re-run safely: OCR skips pages already cached (use `--force` to redo), and
ingest skips chunks whose text is unchanged.

## Layout

```
scripts/scrape.sh           wget mirror
scripts/ocr_newsletters.py  newsletter PDF -> per-page text (host, Apple Vision)
scripts/vision_ocr.swift    Apple Vision OCR helper (compiled on first use)
src/config.py               env-driven settings
src/parse.py                HTML → clean text
src/clean.py                OCR text normalization (de-hyphenate, collapse whitespace)
src/chunk.py                text → overlapping chunks
src/embed.py                Ollama embeddings client
src/sparse.py               BM25 sparse vectors for hybrid retrieval
src/store.py                Qdrant client (hybrid dense + sparse search)
src/newsletter.py           newsletter filename → issue identity
src/ingest.py               site ingest CLI
src/ingest_newsletters.py   newsletter ingest CLI
src/query.py                query CLI
src/web.py                  FastAPI web search UI
web/static/                 single-page UI (index.html, style.css, app.js)
```
