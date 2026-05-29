# Structured Fact Layer (Churches-First) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a structured fact store (SQLite) for church directory / locations / pastors / hierarchy, populated by an offline LLM extraction pass with a human-review gate, and route structured queries to it instead of the semantic RAG.

**Architecture:** Three-step pipeline — `extract` (LLM over chunks → editable `data/facts/facts.json`) → human review → `load` (`facts.json` → `data/facts.db`). At serve time a router sends structured queries to deterministic SQLite lookups (complete, no top-k, no OCR garble); semantic queries keep the existing map-synthesis path. Falls back to semantic if the store is missing.

**Tech Stack:** Python 3.12, SQLite (stdlib `sqlite3`), Qdrant (existing `Store`), Ollama (`qwen3:8b` for extraction, `qwen2.5:7b` for serving), httpx, click, pytest. Tests run with `.venv/bin/python -m pytest`.

---

## File Structure

- Create `src/facts.py` — SQLite store: schema, JSON load, query helpers, formatting, router, structured answering. One module: the fact store owns its access + serving.
- Create `src/extract.py` — offline batch extraction: per-chunk LLM extraction (`qwen3:8b`, bounded concurrency), normalization/dedup, writes `facts.json`.
- Modify `src/config.py` — add `EXTRACT_MODEL`, `EXTRACT_URL`, `EXTRACT_CONCURRENCY`, `ROUTER_ENABLED`, `FACTS_DB`.
- Modify `src/query.py` — route structured queries in `main`; reuse `_chat_once` for structured phrasing.
- Modify `src/web.py` — route structured queries in `query`.
- Create `tests/test_facts.py`, `tests/test_extract.py` — unit tests (no network).

`data/facts.db` and `data/facts/facts.json` are runtime artifacts (gitignored under `data/*`).

---

### Task 1: Config settings

**Files:**
- Modify: `src/config.py`

- [ ] **Step 1: Add settings after `RERANK_CANDIDATES`**

In `src/config.py`, after the line `RERANK_CANDIDATES: int = 20  # candidate pool to rerank down to TOP_K`, add:

```python
    EXTRACT_MODEL: str = "qwen3:8b"   # stronger model for offline fact extraction
    EXTRACT_URL: str = ""             # falls back to OLLAMA_LM_URL
    EXTRACT_CONCURRENCY: int = 3      # bounded so the single-GPU box is not overloaded
    ROUTER_ENABLED: bool = True       # route structured queries to the fact store
    FACTS_DB: str = "data/facts.db"   # SQLite fact store path
```

- [ ] **Step 2: Verify import works**

Run: `.venv/bin/python -c "from src.config import settings; print(settings.EXTRACT_MODEL, settings.FACTS_DB)"`
Expected: `qwen3:8b data/facts.db`

- [ ] **Step 3: Commit**

```bash
git add src/config.py
git commit -m "feat: config for structured fact layer (extract model, router, db path)"
```

---

### Task 2: Fact store schema + connection

**Files:**
- Create: `src/facts.py`
- Test: `tests/test_facts.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_facts.py`:

```python
from src.facts import connect, init_schema


def test_init_schema_creates_tables():
    conn = connect(":memory:")
    init_schema(conn)
    names = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert {"church", "person", "role", "provenance"} <= names
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_facts.py::test_init_schema_creates_tables -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.facts'`

- [ ] **Step 3: Write minimal implementation**

Create `src/facts.py`:

```python
from __future__ import annotations

import sqlite3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS church (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  city TEXT, region TEXT, country TEXT,
  status TEXT, opened TEXT, closed TEXT
);
CREATE TABLE IF NOT EXISTS person (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS role (
  id INTEGER PRIMARY KEY,
  person_id INTEGER NOT NULL REFERENCES person(id),
  church_id INTEGER REFERENCES church(id),
  title TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS provenance (
  id INTEGER PRIMARY KEY,
  entity_type TEXT NOT NULL,
  entity_id INTEGER NOT NULL,
  url TEXT, excerpt TEXT
);
"""


def connect(path: str = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA)
    conn.commit()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_facts.py::test_init_schema_creates_tables -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/facts.py tests/test_facts.py
git commit -m "feat: fact store schema + connection"
```

---

### Task 3: Load facts from JSON (idempotent rebuild)

**Files:**
- Modify: `src/facts.py`
- Test: `tests/test_facts.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_facts.py`:

```python
from src.facts import load_from_json

_SAMPLE = {
    "churches": [
        {"name": "Lakeview Christian Life Church", "city": "Bridgeville",
         "region": "Pennsylvania", "country": "USA", "status": "open",
         "provenance": [{"url": "newsletter://spring-2010", "excerpt": "Lakeview..."}]},
        {"name": "Christian Life Church Kharagpur", "city": "Kharagpur",
         "region": None, "country": "India", "status": "open", "provenance": []},
    ],
    "people": [
        {"name": "Norman H. James Sr.",
         "roles": [{"church": "Lakeview Christian Life Church", "title": "senior apostle"}],
         "provenance": []},
    ],
}


def test_load_from_json_populates_and_is_idempotent():
    conn = connect(":memory:")
    load_from_json(conn, _SAMPLE)
    load_from_json(conn, _SAMPLE)  # second load must not duplicate
    assert conn.execute("SELECT COUNT(*) FROM church").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM person").fetchone()[0] == 1
    role = conn.execute(
        "SELECT p.name, c.name AS church, r.title FROM role r "
        "JOIN person p ON p.id=r.person_id JOIN church c ON c.id=r.church_id").fetchone()
    assert role["church"] == "Lakeview Christian Life Church"
    assert role["title"] == "senior apostle"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_facts.py::test_load_from_json_populates_and_is_idempotent -v`
Expected: FAIL — `ImportError: cannot import name 'load_from_json'`

- [ ] **Step 3: Write minimal implementation**

Add to `src/facts.py`:

```python
def load_from_json(conn: sqlite3.Connection, data: dict) -> None:
    """Full rebuild from a facts dict. Idempotent: wipes tables, then inserts."""
    init_schema(conn)
    for table in ("provenance", "role", "person", "church"):
        conn.execute(f"DELETE FROM {table}")

    def _prov(entity_type: str, entity_id: int, items: list) -> None:
        for p in items or []:
            conn.execute(
                "INSERT INTO provenance(entity_type, entity_id, url, excerpt) "
                "VALUES (?,?,?,?)",
                (entity_type, entity_id, p.get("url"), p.get("excerpt")))

    church_id: dict[str, int] = {}
    for c in data.get("churches", []):
        cur = conn.execute(
            "INSERT INTO church(name, city, region, country, status, opened, closed) "
            "VALUES (?,?,?,?,?,?,?)",
            (c["name"], c.get("city"), c.get("region"), c.get("country"),
             c.get("status"), c.get("opened"), c.get("closed")))
        church_id[c["name"]] = cur.lastrowid
        _prov("church", cur.lastrowid, c.get("provenance"))

    for person in data.get("people", []):
        cur = conn.execute("INSERT INTO person(name) VALUES (?)", (person["name"],))
        pid = cur.lastrowid
        _prov("person", pid, person.get("provenance"))
        for r in person.get("roles", []):
            conn.execute(
                "INSERT INTO role(person_id, church_id, title) VALUES (?,?,?)",
                (pid, church_id.get(r.get("church")), r["title"]))
    conn.commit()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_facts.py::test_load_from_json_populates_and_is_idempotent -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/facts.py tests/test_facts.py
git commit -m "feat: idempotent JSON->SQLite load for fact store"
```

---

### Task 4: Query helpers

**Files:**
- Modify: `src/facts.py`
- Test: `tests/test_facts.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_facts.py`:

```python
from src.facts import church_locations, roles_at


def test_church_locations_lists_all_with_location_string():
    conn = connect(":memory:")
    load_from_json(conn, _SAMPLE)
    locs = dict(church_locations(conn))
    assert locs["Lakeview Christian Life Church"] == "Bridgeville, Pennsylvania, USA"
    assert locs["Christian Life Church Kharagpur"] == "Kharagpur, India"


def test_roles_at_church():
    conn = connect(":memory:")
    load_from_json(conn, _SAMPLE)
    rows = roles_at(conn, "Lakeview Christian Life Church")
    assert (rows[0]["name"], rows[0]["title"]) == ("Norman H. James Sr.", "senior apostle")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_facts.py -k "church_locations or roles_at" -v`
Expected: FAIL — `ImportError: cannot import name 'church_locations'`

- [ ] **Step 3: Write minimal implementation**

Add to `src/facts.py`:

```python
def all_churches(conn: sqlite3.Connection) -> list:
    return conn.execute(
        "SELECT name, city, region, country, status FROM church ORDER BY name").fetchall()


def church_locations(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    rows = conn.execute(
        "SELECT name, city, region, country FROM church ORDER BY name").fetchall()
    out = []
    for r in rows:
        loc = ", ".join(x for x in (r["city"], r["region"], r["country"]) if x)
        out.append((r["name"], loc))
    return out


def roles_at(conn: sqlite3.Connection, church_name: str) -> list:
    return conn.execute(
        "SELECT p.name, r.title FROM role r "
        "JOIN person p ON p.id = r.person_id "
        "JOIN church c ON c.id = r.church_id "
        "WHERE c.name = ? ORDER BY r.title", (church_name,)).fetchall()


def all_roles(conn: sqlite3.Connection) -> list:
    return conn.execute(
        "SELECT p.name AS person, c.name AS church, r.title FROM role r "
        "JOIN person p ON p.id = r.person_id "
        "LEFT JOIN church c ON c.id = r.church_id "
        "ORDER BY c.name, r.title").fetchall()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_facts.py -k "church_locations or roles_at" -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/facts.py tests/test_facts.py
git commit -m "feat: fact store query helpers (locations, roles)"
```

---

### Task 5: Router (keyword heuristic + optional LLM fallback)

**Files:**
- Modify: `src/facts.py`
- Test: `tests/test_facts.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_facts.py`:

```python
from src.facts import route


def test_route_structured_by_keyword():
    assert route("where were all of the ANTM churches located?") == "structured"
    assert route("who are the pastors of the churches?") == "structured"


def test_route_semantic_default():
    assert route("what doctrines did they teach about baptism?") == "semantic"


def test_route_llm_fallback_when_no_keyword():
    assert route("tell me about Norman", llm_fallback=lambda q: True) == "structured"
    assert route("tell me about Norman", llm_fallback=lambda q: False) == "semantic"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_facts.py -k route -v`
Expected: FAIL — `ImportError: cannot import name 'route'`

- [ ] **Step 3: Write minimal implementation**

Add to `src/facts.py`:

```python
from collections.abc import Callable

_STRUCT_KEYWORDS = (
    "church", "churches", "located", "location", "where are", "where were",
    "pastor", "elder", "bishop", "apostle", "hierarchy", "directory",
    "who leads", "who led", "role", "roles", "members", "member churches",
)


def route(question: str, llm_fallback: Callable[[str], bool] | None = None) -> str:
    """'structured' if the question matches the fact-store domain, else 'semantic'."""
    q = question.lower()
    if any(k in q for k in _STRUCT_KEYWORDS):
        return "structured"
    if llm_fallback is not None:
        return "structured" if llm_fallback(question) else "semantic"
    return "semantic"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_facts.py -k route -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/facts.py tests/test_facts.py
git commit -m "feat: query router (keyword + LLM fallback)"
```

---

### Task 6: Structured answering

**Files:**
- Modify: `src/facts.py`
- Test: `tests/test_facts.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_facts.py`:

```python
from src.facts import answer_structured


def test_answer_structured_locations_feeds_clean_facts():
    conn = connect(":memory:")
    load_from_json(conn, _SAMPLE)
    captured = {}

    def fake_chat(messages):
        captured["user"] = messages[-1]["content"]
        return "All ANTM churches and where they are located: ..."

    out = answer_structured("where were all churches located?", conn, chat_fn=fake_chat)
    assert "Bridgeville, Pennsylvania, USA" in captured["user"]
    assert "Kharagpur, India" in captured["user"]
    assert out.startswith("All ANTM churches")


def test_answer_structured_empty_store_is_not_found():
    conn = connect(":memory:")
    from src.facts import init_schema
    init_schema(conn)

    def boom(messages):
        raise AssertionError("must not call the LLM with no facts")

    out = answer_structured("where were all churches located?", conn, chat_fn=boom)
    assert out == "Not found in source material."
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_facts.py -k answer_structured -v`
Expected: FAIL — `ImportError: cannot import name 'answer_structured'`

- [ ] **Step 3: Write minimal implementation**

Add to `src/facts.py`:

```python
NOT_FOUND = "Not found in source material."

_ROLE_KEYWORDS = ("pastor", "elder", "bishop", "apostle", "hierarchy",
                  "role", "roles", "who leads", "who led")

_STRUCT_ANSWER_SYSTEM = (
    "You answer using ONLY the facts listed below, which were extracted from the "
    "ANTM church records. List them clearly. If the facts do not address the "
    f'question, reply exactly: "{NOT_FOUND}" Do not use outside knowledge.'
)


def _default_chat(messages: list[dict]) -> str:
    from src.query import _chat_once  # lazy import avoids a circular import
    return _chat_once(messages)


def answer_structured(question: str, conn: sqlite3.Connection, chat_fn=None) -> str:
    chat_fn = chat_fn or _default_chat
    q = question.lower()
    if any(k in q for k in _ROLE_KEYWORDS):
        rows = all_roles(conn)
        facts = "\n".join(
            f"- {r['person']} — {r['title']}"
            + (f" at {r['church']}" if r["church"] else "")
            for r in rows)
        kind = "ANTM church leadership and roles"
    else:
        facts = "\n".join(f"- {name}: {loc}" for name, loc in church_locations(conn))
        kind = "ANTM member churches and their locations"
    if not facts.strip():
        return NOT_FOUND
    messages = [
        {"role": "system", "content": _STRUCT_ANSWER_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\n{kind}:\n{facts}"},
    ]
    return chat_fn(messages)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_facts.py -k answer_structured -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/facts.py tests/test_facts.py
git commit -m "feat: structured answering over clean facts"
```

---

### Task 7: Extraction — normalize/dedup (pure)

**Files:**
- Create: `src/extract.py`
- Test: `tests/test_extract.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_extract.py`:

```python
from src.extract import _normalize


def test_normalize_dedupes_churches_and_merges_fields():
    candidates = [
        {"churches": [{"name": "Lakeview Christian Life Church", "city": "Bridgeville",
                       "country": "USA", "_prov": {"url": "newsletter://spring-2010"}}]},
        {"churches": [{"name": "lakeview christian life church ", "region": "Pennsylvania",
                       "_prov": {"url": "newsletter://fall-2011"}}]},
    ]
    out = _normalize(candidates)
    assert len(out["churches"]) == 1
    c = out["churches"][0]
    assert c["city"] == "Bridgeville"
    assert c["region"] == "Pennsylvania"          # merged from the second mention
    assert c["country"] == "USA"
    assert len(c["provenance"]) == 2              # both mentions recorded
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_extract.py::test_normalize_dedupes_churches_and_merges_fields -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.extract'`

- [ ] **Step 3: Write minimal implementation**

Create `src/extract.py`:

```python
from __future__ import annotations


def _norm_key(name: str) -> str:
    return " ".join(name.split()).strip().lower()


def _normalize(candidates: list[dict]) -> dict:
    """Merge per-chunk extraction candidates into deduped canonical records."""
    churches: dict[str, dict] = {}
    people: dict[str, dict] = {}

    for cand in candidates:
        for c in cand.get("churches", []):
            key = _norm_key(c.get("name", ""))
            if not key:
                continue
            rec = churches.setdefault(key, {
                "name": c["name"], "city": None, "region": None,
                "country": None, "status": None, "provenance": []})
            for f in ("city", "region", "country", "status"):
                if not rec[f] and c.get(f):
                    rec[f] = c[f]
            if c.get("_prov"):
                rec["provenance"].append(c["_prov"])
        for p in cand.get("people", []):
            key = _norm_key(p.get("name", ""))
            if not key:
                continue
            rec = people.setdefault(key, {"name": p["name"], "roles": [], "provenance": []})
            for r in p.get("roles", []):
                if r not in rec["roles"]:
                    rec["roles"].append(r)
            if p.get("_prov"):
                rec["provenance"].append(p["_prov"])

    return {"churches": list(churches.values()), "people": list(people.values())}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_extract.py::test_normalize_dedupes_churches_and_merges_fields -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/extract.py tests/test_extract.py
git commit -m "feat: extraction normalize/dedup pass"
```

---

### Task 8: Extraction — per-chunk LLM call (parse + provenance)

**Files:**
- Modify: `src/extract.py`
- Test: `tests/test_extract.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_extract.py`:

```python
from src.extract import _extract_chunk


def test_extract_chunk_parses_json_and_attaches_provenance():
    def fake_json_chat(text):
        return {"churches": [{"name": "Franklin Christian Life Church",
                              "city": "Franklin", "region": "Tennessee", "country": "USA"}],
                "people": [{"name": "Eric James", "roles": [{"church": "Franklin Christian Life Church",
                                                             "title": "pastor"}]}]}

    out = _extract_chunk("...Franklin, Tennessee...", "newsletter://spring-2004",
                         chat_json=fake_json_chat)
    assert out["churches"][0]["_prov"]["url"] == "newsletter://spring-2004"
    assert out["people"][0]["_prov"]["url"] == "newsletter://spring-2004"
    assert out["churches"][0]["name"] == "Franklin Christian Life Church"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_extract.py::test_extract_chunk_parses_json_and_attaches_provenance -v`
Expected: FAIL — `ImportError: cannot import name '_extract_chunk'`

- [ ] **Step 3: Write minimal implementation**

Add to `src/extract.py`:

```python
import json

import httpx

from src.config import settings

_EXTRACT_SYSTEM = (
    "You extract structured facts from ONE OCR'd church-newsletter passage. "
    "Return JSON with keys \"churches\" and \"people\". For each church: name, city, "
    "region, country, status ('open'/'closed' if stated, else null). For each person: "
    "name and roles (a list of {church, title} where title is pastor / senior pastor / "
    "elder / bishop / apostle / etc.). Use ONLY the passage. If a passage has none, "
    "return {\"churches\": [], \"people\": []}."
)


def _extract_chunk(text: str, url: str, chat_json) -> dict:
    """Extract church/person facts from one chunk; tag each record with provenance."""
    raw = chat_json(text)
    prov = {"url": url, "excerpt": text[:160]}
    for c in raw.get("churches", []):
        c["_prov"] = prov
    for p in raw.get("people", []):
        p["_prov"] = prov
    return {"churches": raw.get("churches", []), "people": raw.get("people", [])}


def _chat_json(text: str) -> dict:
    """One structured-output extraction call against the configured extract model."""
    url = (settings.EXTRACT_URL or settings.OLLAMA_LM_URL).rstrip("/") + "/api/chat"
    payload = {
        "model": settings.EXTRACT_MODEL,
        "messages": [
            {"role": "system", "content": _EXTRACT_SYSTEM},
            {"role": "user", "content": text},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
        "think": False,
    }
    resp = httpx.post(url, json=payload, timeout=None)
    resp.raise_for_status()
    content = resp.json().get("message", {}).get("content", "{}")
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"churches": [], "people": []}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_extract.py::test_extract_chunk_parses_json_and_attaches_provenance -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/extract.py tests/test_extract.py
git commit -m "feat: per-chunk LLM extraction with provenance"
```

---

### Task 9: Extraction CLI (scroll Qdrant, bounded concurrency, write JSON)

**Files:**
- Modify: `src/extract.py`

- [ ] **Step 1: Add the CLI (no unit test — integration, verified by running)**

Add to `src/extract.py`:

```python
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import click

from src.store import Store


def _iter_chunks(collection: str | None):
    store = Store(collection=collection)
    offset = None
    while True:
        batch, offset = store.client.scroll(
            collection_name=store.collection,
            with_payload=["chunk_text", "url"], with_vectors=False,
            limit=256, offset=offset)
        for p in batch:
            payload = p.payload or {}
            yield payload.get("chunk_text", ""), payload.get("url", "")
        if offset is None:
            break


@click.command()
@click.option("--out", default="data/facts/facts.json", help="Output facts JSON path")
@click.option("--collection", default=None, help="Override QDRANT_COLLECTION")
@click.option("--limit", type=int, default=None, help="Process only the first N chunks")
def main(out: str, collection: str | None, limit: int | None) -> None:
    """Extract structured church/person facts from the corpus into a reviewable JSON."""
    chunks = list(_iter_chunks(collection))
    if limit:
        chunks = chunks[:limit]
    click.echo(f"extracting from {len(chunks)} chunks with {settings.EXTRACT_MODEL} "
               f"(concurrency {settings.EXTRACT_CONCURRENCY})...", err=True)

    def work(item):
        text, url = item
        if not text.strip():
            return {"churches": [], "people": []}
        try:
            return _extract_chunk(text, url, _chat_json)
        except httpx.HTTPError as e:
            click.echo(f"  chunk {url} failed: {e}", err=True)
            return {"churches": [], "people": []}

    with ThreadPoolExecutor(max_workers=settings.EXTRACT_CONCURRENCY) as pool:
        candidates = list(pool.map(work, chunks))

    facts = _normalize(candidates)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    click.echo(f"wrote {len(facts['churches'])} churches, {len(facts['people'])} people "
               f"-> {out}", err=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify the CLI imports and shows help**

Run: `.venv/bin/python -m src.extract --help`
Expected: usage text listing `--out`, `--collection`, `--limit`

- [ ] **Step 3: Smoke-test on a few chunks (requires Qdrant + qwen3:8b)**

Run: `QDRANT_URL=http://localhost:6333 .venv/bin/python -m src.extract --limit 30 --out /tmp/facts_smoke.json`
Expected: stderr reports chunk count + "wrote N churches…"; `/tmp/facts_smoke.json` is valid JSON.

- [ ] **Step 4: Commit**

```bash
git add src/extract.py
git commit -m "feat: extraction CLI (scroll corpus, bounded concurrency, write facts.json)"
```

---

### Task 10: `facts load` CLI

**Files:**
- Modify: `src/facts.py`

- [ ] **Step 1: Add a click CLI to load JSON into the db**

Add to the bottom of `src/facts.py`:

```python
import json as _json
from pathlib import Path

import click

from src.config import settings


@click.command()
@click.argument("facts_json", default="data/facts/facts.json")
def main(facts_json: str) -> None:
    """Load a reviewed facts JSON into the SQLite fact store (full rebuild)."""
    data = _json.loads(Path(facts_json).read_text(encoding="utf-8"))
    Path(settings.FACTS_DB).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(settings.FACTS_DB)
    load_from_json(conn, data)
    n_c = conn.execute("SELECT COUNT(*) FROM church").fetchone()[0]
    n_p = conn.execute("SELECT COUNT(*) FROM person").fetchone()[0]
    click.echo(f"loaded {n_c} churches, {n_p} people -> {settings.FACTS_DB}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify load works against the smoke JSON**

Run: `.venv/bin/python -m src.facts /tmp/facts_smoke.json && sqlite3 data/facts.db "SELECT name, city, country FROM church LIMIT 5"`
Expected: "loaded N churches…" then rows printed.

- [ ] **Step 3: Commit**

```bash
git add src/facts.py
git commit -m "feat: facts load CLI (json -> sqlite)"
```

---

### Task 11: Human-review gate (manual step — not code)

**Files:** none

- [ ] **Step 1: Run the full extraction**

Run: `QDRANT_URL=http://localhost:6333 .venv/bin/python -m src.extract --out data/facts/facts.json`
Expected: `data/facts/facts.json` with the ~8 member churches and their pastors/roles.

- [ ] **Step 2: Review and correct `data/facts/facts.json` by hand**

Open the file. Verify church names/locations against the directory footers (Lakeview/Bridgeville PA, Westerville OH, Volta Redonda Brazil, Bowdoin Maine, North Ridgeville OH, Franklin TN, Kharagpur India, plus any from other years). Fix OCR misreads, merge any missed duplicates, correct wrong church↔pastor links. Provenance excerpts show where each came from.

- [ ] **Step 3: Load the reviewed facts**

Run: `.venv/bin/python -m src.facts data/facts/facts.json`
Expected: "loaded N churches, M people -> data/facts.db"

---

### Task 12: Wire router into CLI and web

**Files:**
- Modify: `src/query.py:main` (the `@click.command` function)
- Modify: `src/web.py:query`

- [ ] **Step 1: Wire the CLI (`src/query.py`)**

In `src/query.py`, inside `main`, replace the block:

```python
    k = top_k or settings.TOP_K
    store = Store()

    with EmbedClient() as embedder:
        hits = retrieve(store, embedder, q, top_k=k, source=source)
    if not hits:
        click.echo("Not found in source material.")
        click.echo("\nReferences:\n  (none)")
        return
```

with:

```python
    k = top_k or settings.TOP_K

    from pathlib import Path as _Path

    from src import facts as facts_mod

    if (settings.ROUTER_ENABLED and _Path(settings.FACTS_DB).exists()
            and facts_mod.route(q) == "structured"):
        conn = facts_mod.connect(settings.FACTS_DB)
        click.echo(facts_mod.answer_structured(q, conn))
        return

    store = Store()

    with EmbedClient() as embedder:
        hits = retrieve(store, embedder, q, top_k=k, source=source)
    if not hits:
        click.echo("Not found in source material.")
        click.echo("\nReferences:\n  (none)")
        return
```

- [ ] **Step 2: Wire the web (`src/web.py`)**

In `src/web.py`, add an import near the top with the other `from src...` imports:

```python
from src import facts as facts_mod
```

Then in `query`, immediately after the empty-question guard (`if not q: return QueryResponse(...)`), insert:

```python
    if (settings.ROUTER_ENABLED and Path(settings.FACTS_DB).exists()
            and facts_mod.route(q) == "structured"):
        conn = facts_mod.connect(settings.FACTS_DB)
        return QueryResponse(answer=facts_mod.answer_structured(q, conn), sources=[])
```

(`Path` is already imported in `web.py`.)

- [ ] **Step 3: Verify full unit suite still passes**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: PASS (all tests green)

- [ ] **Step 4: Commit**

```bash
git add src/query.py src/web.py
git commit -m "feat: route structured queries to the fact store (CLI + web)"
```

---

### Task 13: Live verification + regression

**Files:** none (verification)

- [ ] **Step 1: Restart the web container to load new code**

Run: `docker restart antm-web && sleep 4`
Expected: `antm-web`

- [ ] **Step 2: Target query now answers completely**

Run:
```bash
curl -s -X POST localhost:8000/api/query -H 'Content-Type: application/json' \
  -d '{"question":"where were all of the ANTM churches located?"}' | python3 -m json.tool
```
Expected: an answer enumerating all member-church locations (Bridgeville PA, Westerville OH, Volta Redonda Brazil, Bowdoin Maine, North Ridgeville OH, Franklin TN, Kharagpur India, …) — not "Not found".

- [ ] **Step 3: Structured regression — pastors/roles**

Run:
```bash
curl -s -X POST localhost:8000/api/query -H 'Content-Type: application/json' \
  -d '{"question":"who were the pastors of the ANTM churches?"}' | python3 -m json.tool
```
Expected: a list of people with their roles/churches.

- [ ] **Step 4: Semantic regression — doctrine query still uses RAG**

Run:
```bash
curl -s -X POST localhost:8000/api/query -H 'Content-Type: application/json' \
  -d '{"question":"what is the Christian Life Series?"}' | python3 -m json.tool
```
Expected: a synthesized answer with `sources` (semantic path, unchanged).

- [ ] **Step 5: Grounding regression — unanswerable still declines**

Run:
```bash
curl -s -X POST localhost:8000/api/query -H 'Content-Type: application/json' \
  -d '{"question":"who were the direct children of the James seniors?"}' | python3 -m json.tool
```
Expected: "Not found in source material." (this slice does not populate family data; the router may send it to semantic, which declines).

- [ ] **Step 6: Commit any eval/docs updates**

```bash
git add -A
git commit -m "test: verify structured fact layer end-to-end (churches slice)"
```

---

## Self-Review

**Spec coverage:**
- Schema (church/person/role/provenance) → Task 2. ✓
- extract→review→load pipeline → Tasks 7–11. ✓
- Query helpers (locations, roles, directory) → Task 4. ✓
- Router + structured answering → Tasks 5–6. ✓
- Wiring CLI + web with graceful fallback → Task 12 (guards on `FACTS_DB` existing). ✓
- Model config (EXTRACT_MODEL qwen3:8b, EXTRACT_URL, concurrency, ROUTER_ENABLED) → Task 1; used in Tasks 8–9. ✓
- Human-review gate → Task 11. ✓
- Bounded concurrency (no 20-parallel overload) → `EXTRACT_CONCURRENCY=3` in Tasks 1, 9. ✓
- Live verification incl. regressions → Task 13. ✓
- Pastors #5 / locations #6 / directory #4 / hierarchy #8 covered; family #7 + events #9/#10 explicitly deferred (Task 13 Step 5 notes the family query stays "Not found"). ✓

**Type consistency:** `connect`, `init_schema`, `load_from_json`, `church_locations`, `roles_at`, `all_roles`, `route`, `answer_structured` names are consistent across Tasks 2–6 and the wiring in Task 12. `facts.json` shape (`churches`/`people` with `provenance`, `people[].roles=[{church,title}]`) is consistent across Tasks 3, 7, 8. Extraction record key `_prov` (Task 8) is consumed by `_normalize` (Task 7). ✓

**Placeholder scan:** No TBD/TODO; every code step has complete code. Task 9/11 are integration/manual by nature, with exact commands. ✓

**Note:** Two `main()` click commands exist — `src/extract.py:main` and `src/facts.py:main` — invoked as `python -m src.extract` and `python -m src.facts` respectively. Distinct modules, no collision.
