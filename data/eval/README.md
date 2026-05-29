# Retrieval eval gold set

`gold.jsonl` — one JSON object per line:

```json
{"question": "...", "relevant_urls": ["https://...", "newsletter://..."], "relevant_substrings": ["..."], "note": "..."}
```

- `relevant_urls` — URLs of chunks that *should* be retrieved. Join key is
  `SearchHit.url`. Primary relevance signal.
- `relevant_substrings` (optional) — a hit also counts relevant if its
  `chunk_text` contains any of these. Use for newsletter factoids where the
  right *page* (URL) is coarse — the factoid lives in one specific chunk, and
  interleaved-article OCR pages share a URL across unrelated factoids.
- `note` (optional) — labeling provenance. `OCR-interleave` marks the known
  failure mode (good factoid chunk surfaces ~rank 10).

## Running

```bash
python -m src.eval --gold data/eval/gold.jsonl --top-k 20            # table
python -m src.eval --gold data/eval/gold.jsonl --top-k 20 --json     # diffable
python -m src.eval --gold data/eval/gold.jsonl --verbose             # per-query
```

## Labeling workflow

Inspect candidate URLs/chunks for a question, then add the record:

```bash
python -m src.query "your question" --show-context --all-sources
```

URLs are `https://www.wellspringquestions.com/<slug>.html` (site) and
`newsletter://<season-year>` (newsletters).

## Measuring an alternate embedding model (e.g. bge-m3)

1. Ingest the corpus into a separate collection with `EMBED_MODEL=bge-m3`,
   `EMBED_DIM=1024`.
2. Score it without touching `.env`:
   ```bash
   python -m src.eval --collection wellspring_bgem3 --embed-model bge-m3 --json > runs/bgem3.json
   python -m src.eval --json > runs/baseline.json
   ```
3. Diff `runs/baseline.json` vs `runs/bgem3.json`.
