# Structured fact layer — design (churches-first slice)

## Context

The knowledge base must answer two kinds of question about the ANTM churches:

- **Semantic / thematic** (doctrines, theological flavor, views on other denominations).
  Vector RAG + map-synthesis already handles these. Unchanged by this work.
- **Structured / relational** (directory of churches, locations, pastors, hierarchy/roles,
  family trees, open/close dates, membership events). This is what top-k RAG is worst at —
  and every hard failure this session ("church in India", "all church locations",
  "grandchildren") was a structured query leaking through the semantic pipeline.

Three live debugging rounds proved a knob-tuning dead end: cranking top_k, reranking, and
prompt-loosening either failed, broke grounding (hallucinated answers to unanswerable
questions), or overloaded the single-GPU Ollama box (20 parallel calls → disconnects).
Root reason: you cannot reliably reconstruct a *complete, relational* answer by retrieving
k garbled OCR chunks and hoping an LLM enumerates them without inventing. The answer data
(member-church directory footers, officer rosters) is structured data destroyed by OCR,
scattered and duplicated across ~6 newsletters, and ranked low (positions 17–30).

**Fix:** extract the structured facts **once, offline**, into a clean queryable store, then
**route** structured queries to it. Extraction concurrency is controlled (batch job), so the
query-time hallucination and overload problems disappear. OCR garble is cleaned once, not
re-fought per query.

## Goals (this slice)

Serve targets #4 directory, #5 pastors, #6 locations, #8 hierarchy/roles — the church cluster,
which shares one source (directory footer + officer roster). Build the layer end-to-end so
later slices (family trees #7, open/close + membership events #9/#10) extend it without rework.

## Non-goals (deferred)

Family-tree and event extraction (#7, #9, #10) — schema is left extensible but unpopulated.
No change to the semantic RAG path. No re-OCR of source scans.

## Architecture

```
Ingestion (exists):     corpus → chunks → Qdrant                 [semantic layer]
NEW Extraction (batch):  chunks → LLM extract → facts.json (human review) → load → facts.db
Serving:   query → router ─┬─ structured → query facts.db → phrase answer (grounded)
                           └─ semantic   → existing map-synthesis RAG
```

Pipeline is three explicit steps so the **human-review gate** is clean:
`extract` (LLM → editable `data/facts/facts.json`) → **human reviews/edits the JSON** →
`load` (`facts.json` → `data/facts.db`). The JSON is small and diffable; SQLite is what
serves answers (deterministic, complete).

## Fact store — SQLite schema (`data/facts.db`)

```sql
CREATE TABLE church (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,          -- canonical name
  city TEXT, region TEXT, country TEXT,
  status TEXT,                        -- 'open' | 'closed' | NULL (unknown)
  opened TEXT, closed TEXT            -- date strings; populated in a later slice
);
CREATE TABLE person (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE
);
CREATE TABLE role (                   -- person holds a title, optionally at a church
  id INTEGER PRIMARY KEY,
  person_id INTEGER NOT NULL REFERENCES person(id),
  church_id INTEGER REFERENCES church(id),   -- NULL = org-level role (e.g. ANTM apostle)
  title TEXT NOT NULL                 -- 'pastor','senior pastor','elder','bishop','apostle',...
);
CREATE TABLE provenance (             -- every fact traces to its source
  id INTEGER PRIMARY KEY,
  entity_type TEXT NOT NULL,          -- 'church' | 'person' | 'role'
  entity_id INTEGER NOT NULL,
  url TEXT, excerpt TEXT
);
```

`facts.json` mirrors this: `{churches:[...], people:[...], roles:[...]}` with a `provenance`
list per record. Family/event tables are added in a later slice; nothing here blocks them.

## Components

### 1. `src/facts.py` — store access + serving (TDD)
- `connect(path)`, `init_schema(conn)`, `load_from_json(conn, data)` — idempotent load.
- Query helpers (deterministic, unit-tested against an in-memory db):
  `all_churches(conn)`, `church_locations(conn)`, `pastors_of(conn, church)`,
  `roles_at(conn, church)`, `people_with_role(conn, title)`.
- `format_facts(rows)` — render rows into a compact evidence block for the LLM.

### 2. `src/extract.py` — batch extraction (offline)
- Scrolls Qdrant chunk payloads (`chunk_text`, `url`) — reuses the existing `Store` client.
- Per chunk: one LLM call with `format=json` (Ollama structured output) using `_EXTRACT_SYSTEM`
  — "extract churches (name, city, region, country, status) and people with church roles;
  output JSON; empty if none." Bounded concurrency (`EXTRACT_CONCURRENCY`, default 3) so the
  single-GPU box is not overloaded (the 20-parallel mistake from this session).
- **Normalize/resolve pass**: one LLM call (or rule+fuzzy) over accumulated candidates →
  canonical churches/people (dedupe OCR variants: "Christian Life Church Kharagpur India"
  appears in 6 newsletters → one record with 6 provenance entries).
- Writes `data/facts/facts.json` (NOT the db) for the human-review gate.
- CLI: `python -m src.extract --out data/facts/facts.json [--limit N]`.

### 3. `src/facts.py` load CLI
- `python -m src.facts load data/facts/facts.json` → writes `data/facts.db`.

### 4. Router + wiring
- `route(question) -> "structured" | "semantic"` in `src/facts.py`: one cheap LLM classifier
  call returning a structured flag + intent (churches/locations/pastors/hierarchy), with a
  keyword fast-path (church, churches, located, location, pastor, elder, bishop, directory,
  hierarchy, "who leads", "where are"). Configurable; defaults on.
- `answer_structured(question, conn) -> str`: pick the query helper by intent, fetch exact
  rows, feed only those clean rows to the LLM to phrase a grounded answer (or format directly
  for pure list/directory). Complete by construction — no top-k, no garble.
- Wire into `src/query.py::main` and `src/web.py::query`: route first; structured → fact
  answer; semantic → existing `retrieve` + map-synthesis. Falls back to semantic if the fact
  store is empty/missing (so the system degrades gracefully before extraction is run).

### 5. Eval
- Extend with structured gold: e.g. "where were all of the ANTM churches located?" → the
  expected location set. Assert completeness against `facts.db` (deterministic) and a live
  answer check. This is the answer-correctness instrument the retrieval-only harness lacks.

## Model configuration

New settings (in `src/config.py`):
```python
EXTRACT_MODEL: str = "qwen3:8b"      # stronger model for extraction quality
EXTRACT_URL: str = ""                # falls back to OLLAMA_LM_URL
EXTRACT_CONCURRENCY: int = 3         # bounded; protects the single-GPU box
ROUTER_ENABLED: bool = True          # route structured queries to the fact store
```
**Prerequisite:** `qwen3:8b` is not yet on the box. Run `ollama pull qwen3:8b` on
192.168.50.46 before extraction. Extraction falls back to `qwen2.5:7b` (with a warning) if
`EXTRACT_MODEL` is unavailable, so the pipeline still runs. Serving/router keep using
`LM_MODEL` (qwen2.5:7b).

## Human-review gate

`extract` writes `facts.json` only. The user reviews/edits it (fix misread OCR, wrong
church→pastor links) before `load` writes `facts.db`. Provenance excerpts in the JSON make
review fast. Re-running `load` is idempotent.

## Implementation phases

1. `facts.py`: schema + load + query helpers (TDD, in-memory db).
2. `extract.py`: extraction + normalize → `facts.json`; model configurable, bounded concurrency.
3. **Human review** of `facts.json` (+ pull `qwen3:8b`).
4. `load` to `facts.db`; router + `answer_structured`; wire into CLI/web (TDD router/format).
5. Eval + live verify: "all church locations" answers completely; regressions hold
   (unanswerable → "Not found"; semantic queries unchanged).

## Verification

- `pytest tests/` — query helpers, router classification, load idempotency, format (no network).
- `python -m src.extract` → inspect `facts.json` (the ~8 member churches with locations + roles).
- `python -m src.facts load …` → `sqlite3 data/facts.db "SELECT name,city,country FROM church"`.
- Live (after `docker restart antm-web`): "where were all of the ANTM churches located?" →
  complete list; "Was there a church in India?" → yes; unanswerable → "Not found"; a doctrine
  question → still answered by semantic RAG.

## Risks

- **Extraction quality** on garbled OCR — mitigated by stronger model (qwen3:8b) + human review.
- **Router misclassification** — keyword fast-path + LLM fallback; graceful fallback to semantic.
- **Entity resolution** (OCR name variants) — handled in the normalize pass; human review backstops.
- **Scope creep** into family/events — explicitly deferred; schema extensible.
