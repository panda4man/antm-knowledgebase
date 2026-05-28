# antm-knowledgebase

Self-hosted vector knowledge base over [wellspringquestions.com](https://www.wellspringquestions.com/).
Mirrors the site, embeds chunks via local Ollama, stores them in Qdrant, and answers natural-language
questions with grounded, cited answers.

## Stack

- **Scrape:** `wget` mirror → `data/site/`
- **Embed:** `nomic-embed-text` on Ollama (`192.168.50.46:11435`)
- **LLM:** `qwen2.5:7b` on Ollama (`192.168.50.46:11434`)
- **Vector DB:** Qdrant in local Docker (`localhost:6333`)
- **Interface:** Python CLI (`src.ingest`, `src.query`)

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

## Re-ingest

`src.ingest` deduplicates by chunk content hash. Re-running after a fresh `scripts/scrape.sh`
will only embed chunks whose text changed.

## Layout

```
scripts/scrape.sh    wget mirror
src/config.py        env-driven settings
src/parse.py         HTML → clean text
src/chunk.py         text → overlapping chunks
src/embed.py         Ollama embeddings client
src/store.py         Qdrant client
src/ingest.py        ingest CLI
src/query.py         query CLI
```
