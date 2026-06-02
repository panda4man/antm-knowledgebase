from __future__ import annotations

import copy
import json as _json
import re
import sqlite3
from collections.abc import Callable
from pathlib import Path

import click

from src.config import settings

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
CREATE TABLE IF NOT EXISTS family_relation (
  id INTEGER PRIMARY KEY,
  person_id INTEGER NOT NULL REFERENCES person(id),
  related_name TEXT NOT NULL,
  relation TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS membership_event (
  id INTEGER PRIMARY KEY,
  person_id INTEGER REFERENCES person(id),
  church_id INTEGER REFERENCES church(id),
  event_type TEXT NOT NULL,
  date TEXT,
  note TEXT
);
CREATE TABLE IF NOT EXISTS newsletter_issue (
  id INTEGER PRIMARY KEY,
  source_id TEXT NOT NULL UNIQUE,
  stem TEXT NOT NULL,
  season TEXT,
  year INTEGER,
  volume INTEGER,
  issue_num INTEGER,
  pub_date TEXT
);
CREATE TABLE IF NOT EXISTS semantic_chunk (
  id INTEGER PRIMARY KEY,
  url TEXT NOT NULL,
  chunk_index INTEGER NOT NULL,
  doctrines TEXT,
  other_doctrines TEXT,
  themes TEXT,
  tone TEXT,
  sentiment TEXT,
  UNIQUE(url, chunk_index)
);
CREATE TABLE IF NOT EXISTS org_era (
  id         INTEGER PRIMARY KEY,
  name       TEXT NOT NULL UNIQUE,
  year_start INTEGER,
  year_end   INTEGER,
  summary    TEXT,
  source     TEXT NOT NULL DEFAULT 'corpus'
);
CREATE TABLE IF NOT EXISTS org_event (
  id          INTEGER PRIMARY KEY,
  era_id      INTEGER REFERENCES org_era(id),
  event_type  TEXT NOT NULL,
  date        TEXT,
  date_approx TEXT,
  actor       TEXT,
  subject     TEXT,
  church_id   INTEGER REFERENCES church(id),
  description TEXT NOT NULL,
  confidence  TEXT NOT NULL DEFAULT 'corpus',
  source      TEXT,
  excerpt     TEXT
);
CREATE TABLE IF NOT EXISTS org_narrative_provenance (
  id          INTEGER PRIMARY KEY,
  entity_type TEXT NOT NULL,
  entity_id   INTEGER NOT NULL,
  url         TEXT,
  excerpt     TEXT
);
"""

_VOL_RE = re.compile(
    r"(?:volume|vol)\.?\s*(\d+)[,\s]+(?:number|no|num)\.?\s*(\d+)",
    re.IGNORECASE,
)


def connect(path: str = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA)
    conn.commit()


def load_from_json(conn: sqlite3.Connection, data: dict) -> None:
    """Full rebuild from a facts dict. Idempotent: wipes tables, then inserts."""
    init_schema(conn)
    for table in ("provenance", "membership_event", "family_relation",
                  "role", "person", "church"):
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
        for f in person.get("family", []):
            rel_name = f.get("person", "").strip()
            rel_type = f.get("relation", "").strip()
            if not rel_name or not rel_type:
                continue
            conn.execute(
                "INSERT INTO family_relation(person_id, related_name, relation) "
                "VALUES (?,?,?)",
                (pid, rel_name, rel_type))
        for ev in person.get("events", []):
            ev_type = ev.get("type", "").strip()
            if not ev_type:
                continue
            conn.execute(
                "INSERT INTO membership_event(person_id, church_id, event_type, date, note) "
                "VALUES (?,?,?,?,?)",
                (pid, church_id.get(ev.get("church")), ev_type,
                 ev.get("date"), ev.get("note")))
    conn.commit()


def load_semantic_json(conn: sqlite3.Connection, records: list[dict]) -> int:
    """Upsert semantic chunk tags from extract_semantic output. Returns inserted count."""
    init_schema(conn)
    count = 0
    for rec in records:
        conn.execute(
            "INSERT OR REPLACE INTO semantic_chunk"
            "(url, chunk_index, doctrines, other_doctrines, themes, tone, sentiment) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                rec.get("url", ""),
                rec.get("chunk_index", 0),
                _json.dumps(rec.get("doctrines", [])),
                _json.dumps(rec.get("other_doctrines", [])),
                _json.dumps(rec.get("themes", [])),
                rec.get("tone", ""),
                rec.get("sentiment", ""),
            ),
        )
        count += 1
    conn.commit()
    return count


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


def family_relations(conn: sqlite3.Connection, person_name: str) -> list:
    row = conn.execute("SELECT id FROM person WHERE name=?", (person_name,)).fetchone()
    if row is None:
        return []
    return conn.execute(
        "SELECT related_name, relation FROM family_relation "
        "WHERE person_id=? ORDER BY relation", (row["id"],)).fetchall()


def person_events(conn: sqlite3.Connection, person_name: str) -> list:
    row = conn.execute("SELECT id FROM person WHERE name=?", (person_name,)).fetchone()
    if row is None:
        return []
    return conn.execute(
        "SELECT ev.event_type, ev.date, ev.note, c.name AS church "
        "FROM membership_event ev "
        "LEFT JOIN church c ON c.id = ev.church_id "
        "WHERE ev.person_id=? ORDER BY ev.date", (row["id"],)).fetchall()


def church_dates(conn: sqlite3.Connection) -> list:
    """Returns (name, opened, closed) for churches with any date populated."""
    return conn.execute(
        "SELECT name, opened, closed FROM church "
        "WHERE opened IS NOT NULL OR closed IS NOT NULL "
        "ORDER BY name").fetchall()


_NARRATIVE_KEYWORDS = (
    "history of antm", "history of the church", "historical",
    "founding era", "growth era", "decline era", "2023 transition",
    "the narrative", "trajectory", "story of antm",
    "what happened to the james", "what happened to antm",
    "otis", "the coup", "ouster", "expelled from", "takeover",
    "leadership change", "church merger",
    "over the years", "throughout the years",
    "how did antm", "antm grow", "antm decline", "antm shrink",
    "1960s", "1970s",
)

_STRUCT_KEYWORDS = (
    "church", "churches", "located", "location", "where are", "where were",
    "pastor", "elder", "bishop", "apostle", "hierarchy", "directory",
    "who leads", "who led", "role", "roles", "members", "member churches",
    "leader", "leaders", "officer", "officers", "who ran",
    # family
    "children", "child", "grandchildren", "grandchild", "family tree",
    "family", "son", "daughter", "wife", "husband", "spouse", "married",
    "parent", "parents", "sibling", "siblings",
    # events
    "when did", "opened", "closed", "opening", "closing", "founded", "joined", "left", "quit",
    "membership", "leave", "depart",
    # doctrine / semantic
    "believe", "belief", "beliefs", "doctrine", "doctrinal", "teach", "teaches", "teaching",
    "theology", "theological", "stance", "theological position",
    # tone / era
    "tone", "mood", "atmosphere", "spirit of the",
    # themes
    "theme", "themes", "recurring", "common topic",
    # narrative / org history (Layer 3)
    *_NARRATIVE_KEYWORDS,
)

_DOCTRINE_KEYWORDS = (
    "believe", "belief", "beliefs", "doctrine", "doctrinal",
    "teach", "teaches", "teaching", "theology", "theological",
    "stance", "theological position",
)

_TONE_KEYWORDS = (
    "tone", "mood", "atmosphere", "spirit of the",
    "1970s", "1980s", "1990s", "2000s", "2010s",
    "how did the church sound", "how did antm sound",
)

_THEME_KEYWORDS = (
    "theme", "themes", "topic", "topics", "recurring", "common topic", "what topics",
    "what did they write about", "focus", "emphasis",
)


def route(question: str, llm_fallback: Callable[[str], bool] | None = None) -> str:
    """'structured' if the question matches the fact-store domain, else 'semantic'."""
    q = question.lower()
    if any(k in q for k in _STRUCT_KEYWORDS):
        return "structured"
    if llm_fallback is not None:
        return "structured" if llm_fallback(question) else "semantic"
    return "semantic"


NOT_FOUND = "Not found in source material."

_ROLE_KEYWORDS = (
    "pastor", "elder", "bishop", "apostle", "hierarchy",
    "role", "roles", "who leads", "who led",
    "leader", "leaders", "officer", "officers", "who ran",
)

_FAMILY_KEYWORDS = (
    "children", "child", "grandchildren", "grandchild", "family tree",
    "family", "son", "daughter", "wife", "husband", "spouse", "married",
    "parent", "parents", "sibling", "siblings",
)

_EVENT_KEYWORDS = (
    "when did", "opened", "closed", "opening", "closing", "founded", "joined", "left", "quit",
    "membership", "leave", "depart",
)

_STRUCT_ANSWER_SYSTEM = (
    "You answer using ONLY the facts listed below, which were extracted from the "
    "ANTM church records. List them clearly. If the facts do not address the "
    f'question, reply exactly: "{NOT_FOUND}" Do not use outside knowledge.'
)


def _default_chat(messages: list[dict]) -> str:
    from src.query import _chat_once  # lazy import: query.py imports facts.py (router wiring), so a top-level import here would be circular
    return _chat_once(messages)


def answer_cross_layer(question: str, conn: sqlite3.Connection,
                       chat_fn: Callable[[list[dict]], str] | None = None) -> str:
    """Synthesize answer combining Layer 1 (roles) and Layer 2 (doctrine/theme) facts."""
    chat_fn = chat_fn or _default_chat

    role_rows = all_roles(conn)
    role_facts = "\n".join(
        f"- {r['person']} — {r['title']}" + (f" at {r['church']}" if r["church"] else "")
        for r in role_rows
    )

    doc_rows = conn.execute(
        "SELECT doctrines, other_doctrines FROM semantic_chunk "
        "WHERE doctrines != '[]' OR other_doctrines != '[]'"
    ).fetchall()

    if not doc_rows:
        if not role_facts.strip():
            return NOT_FOUND
        messages = [
            {"role": "system", "content": _STRUCT_ANSWER_SYSTEM},
            {"role": "user", "content": f"Question: {question}\n\nANTM leadership:\n{role_facts}"},
        ]
        return chat_fn(messages)

    from collections import Counter
    doc_counts: Counter = Counter()
    for r in doc_rows:
        for d in _json.loads(r["doctrines"] or "[]"):
            doc_counts[d] += 1
    doc_facts = "\n".join(
        f"- {slug}: {n} passage(s)" for slug, n in doc_counts.most_common(20))

    combined = (
        f"ANTM leadership and roles:\n{role_facts}\n\n"
        f"Doctrinal topics (by passage frequency):\n{doc_facts}"
    )
    messages = [
        {"role": "system", "content": _STRUCT_ANSWER_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\n{combined}"},
    ]
    return chat_fn(messages)


def load_narrative_seed(conn: sqlite3.Connection, data: dict) -> tuple[int, int]:
    """Load manually-authored org era and event seed facts. Returns (eras_inserted, events_inserted)."""
    init_schema(conn)
    eras_inserted = 0
    for era in data.get("eras", []):
        conn.execute(
            "INSERT OR REPLACE INTO org_era(name, year_start, year_end, summary, source) "
            "VALUES (?,?,?,?,?)",
            (era["name"], era.get("year_start"), era.get("year_end"),
             era.get("summary"), era.get("source", "seed")))
        eras_inserted += 1

    events_inserted = 0
    for ev in data.get("org_events", []):
        era_row = conn.execute(
            "SELECT id FROM org_era WHERE name=?", (ev.get("era_name"),)).fetchone()
        era_id = era_row["id"] if era_row else None

        church_id = None
        if ev.get("church_name"):
            ch_row = conn.execute(
                "SELECT id FROM church WHERE lower(trim(name))=lower(trim(?))",
                (ev["church_name"],)).fetchone()
            church_id = ch_row["id"] if ch_row else None

        existing = conn.execute(
            "SELECT id FROM org_event WHERE event_type=? "
            "AND coalesce(date,'')=? AND coalesce(actor,'')=? AND coalesce(subject,'')=?",
            (ev["event_type"], ev.get("date") or "",
             ev.get("actor") or "", ev.get("subject") or "")).fetchone()
        if existing is not None:
            continue

        conn.execute(
            "INSERT INTO org_event"
            "(era_id, event_type, date, date_approx, actor, subject, "
            " church_id, description, confidence, source, excerpt) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (era_id, ev["event_type"], ev.get("date"), ev.get("date_approx"),
             ev.get("actor"), ev.get("subject"), church_id,
             ev["description"], ev.get("confidence", "seed"),
             ev.get("source"), ev.get("excerpt")))
        events_inserted += 1

    conn.commit()
    return eras_inserted, events_inserted


def load_org_events_json(conn: sqlite3.Connection, data: dict) -> int:
    """Load corpus-extracted org events (output of extract --org-only) into the fact store."""
    init_schema(conn)
    count = 0
    for ev in data.get("org_events", []):
        confidence = "low"
        if ev.get("excerpt") and ev.get("date"):
            confidence = "high"
        elif ev.get("excerpt"):
            confidence = "medium"

        church_id = None
        if ev.get("church"):
            ch_row = conn.execute(
                "SELECT id FROM church WHERE lower(trim(name))=lower(trim(?))",
                (ev["church"],)).fetchone()
            church_id = ch_row["id"] if ch_row else None

        conn.execute(
            "INSERT INTO org_event"
            "(event_type, date, date_approx, actor, subject, "
            " church_id, description, confidence, source, excerpt) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (ev["event_type"], ev.get("date"), ev.get("date_approx"),
             ev.get("actor"), ev.get("subject"), church_id,
             ev["description"], confidence, ev.get("source"), ev.get("excerpt")))
        count += 1
    conn.commit()
    return count


_NARRATIVE_SYSTEM = (
    "You answer questions about the organizational history and narrative arc of ANTM "
    "(Association of New Testament Ministries) using ONLY the structured facts below. "
    "Facts are organized by era. Events marked confidence='seed' are manually recorded "
    "historical facts not found in the newsletter corpus. "
    "Write in clear historical prose. Cite eras and dates when available. "
    f'If the facts do not address the question, reply exactly: "{NOT_FOUND}" '
    "Do not use outside knowledge."
)


def answer_narrative(question: str, conn: sqlite3.Connection,
                     chat_fn: Callable[[list[dict]], str] | None = None) -> str:
    """Answer a question about ANTM's organizational narrative arc using Layer 3 data."""
    chat_fn = chat_fn or _default_chat

    era_rows = conn.execute(
        "SELECT name, year_start, year_end, summary FROM org_era "
        "ORDER BY year_start NULLS FIRST"
    ).fetchall()

    event_rows = conn.execute(
        "SELECT oe.event_type, oe.date, oe.date_approx, oe.actor, oe.subject, "
        "       oe.description, oe.confidence, oe.excerpt, "
        "       era.name AS era_name, c.name AS church_name "
        "FROM org_event oe "
        "LEFT JOIN org_era era ON era.id = oe.era_id "
        "LEFT JOIN church c ON c.id = oe.church_id "
        "ORDER BY oe.date NULLS LAST, oe.id"
    ).fetchall()

    if not era_rows and not event_rows:
        return NOT_FOUND

    era_lines = [
        f"ERA: {r['name']} "
        f"({r['year_start'] or '?'}–{r['year_end'] or 'present'})\n"
        f"  {r['summary'] or '(no summary)'}"
        for r in era_rows
    ]
    event_lines = [
        f"- [{r['era_name'] or 'unknown era'}] "
        f"{r['date'] or r['date_approx'] or '?'}: "
        f"{r['event_type'].replace('_', ' ').title()} — {r['description']}"
        + (f" [actor: {r['actor']}]" if r["actor"] else "")
        + (f" [subject: {r['subject']}]" if r["subject"] else "")
        + (f" [church: {r['church_name']}]" if r["church_name"] else "")
        + (" [confidence: seed]" if r["confidence"] == "seed" else "")
        for r in event_rows
    ]

    context = "ERAS:\n" + "\n".join(era_lines)
    if event_lines:
        context += "\n\nKEY EVENTS:\n" + "\n".join(event_lines)

    messages = [
        {"role": "system", "content": _NARRATIVE_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\n{context}"},
    ]
    return chat_fn(messages)


def answer_structured(question: str, conn: sqlite3.Connection,
                      chat_fn: Callable[[list[dict]], str] | None = None) -> str:
    chat_fn = chat_fn or _default_chat
    q = question.lower()

    # Layer 3: organizational narrative questions
    if any(k in q for k in _NARRATIVE_KEYWORDS):
        result = answer_narrative(question, conn, chat_fn)
        if result != NOT_FOUND:
            return result

    # Cross-layer: question touches both leadership and doctrine
    if any(k in q for k in _ROLE_KEYWORDS) and any(k in q for k in _DOCTRINE_KEYWORDS):
        result = answer_cross_layer(question, conn, chat_fn)
        if result != NOT_FOUND:
            return result

    if any(k in q for k in _FAMILY_KEYWORDS):
        # Gather all family relations from the DB
        rows = conn.execute(
            "SELECT p.name AS person, fr.related_name, fr.relation "
            "FROM family_relation fr JOIN person p ON p.id = fr.person_id "
            "ORDER BY p.name, fr.relation").fetchall()
        facts = "\n".join(
            f"- {r['person']} — {r['relation']} — {r['related_name']}" for r in rows)
        kind = "ANTM family relations (person — relation — related person)"

    elif any(k in q for k in _EVENT_KEYWORDS):
        # Church dates + membership events
        church_rows = conn.execute(
            "SELECT name, opened, closed FROM church "
            "WHERE opened IS NOT NULL OR closed IS NOT NULL ORDER BY name").fetchall()
        ev_rows = conn.execute(
            "SELECT p.name AS person, ev.event_type, ev.date, ev.note, c.name AS church "
            "FROM membership_event ev "
            "LEFT JOIN person p ON p.id = ev.person_id "
            "LEFT JOIN church c ON c.id = ev.church_id "
            "ORDER BY ev.date").fetchall()
        church_lines = [
            f"- {r['name']}: opened {r['opened'] or '?'}"
            + (f", closed {r['closed']}" if r["closed"] else "")
            for r in church_rows]
        ev_lines = [
            f"- {r['person']} {r['event_type']}"
            + (f" {r['church']}" if r["church"] else "")
            + (f" ({r['date']})" if r["date"] else "")
            + (f" — {r['note']}" if r["note"] else "")
            for r in ev_rows]
        facts = "\n".join(church_lines + ev_lines)
        kind = "ANTM church and membership events"

    elif any(k in q for k in _ROLE_KEYWORDS):
        rows = all_roles(conn)
        facts = "\n".join(
            f"- {r['person']} — {r['title']}"
            + (f" at {r['church']}" if r["church"] else "")
            for r in rows)
        kind = "ANTM church leadership and roles"

    elif any(k in q for k in _DOCTRINE_KEYWORDS):
        rows = conn.execute(
            "SELECT doctrines, other_doctrines FROM semantic_chunk "
            "WHERE doctrines != '[]' OR other_doctrines != '[]'"
        ).fetchall()
        if not rows:
            return NOT_FOUND
        from collections import Counter
        counts: Counter = Counter()
        for r in rows:
            for d in _json.loads(r["doctrines"] or "[]"):
                counts[d] += 1
        other: Counter = Counter()
        for r in rows:
            for d in _json.loads(r["other_doctrines"] or "[]"):
                other[d] += 1
        lines = [f"- {slug}: {n} passage(s)" for slug, n in counts.most_common(30)]
        if other:
            lines.append("\nAdditional topics found in passages:")
            lines += [f"- {slug}: {n}" for slug, n in other.most_common(20)]
        facts = "\n".join(lines)
        kind = "ANTM doctrinal topics (by passage frequency)"

    elif any(k in q for k in _TONE_KEYWORDS):
        rows = conn.execute(
            "SELECT sc.tone, sc.sentiment, ni.year, ni.season "
            "FROM semantic_chunk sc "
            "JOIN newsletter_issue ni ON ni.source_id = sc.url "
            "WHERE sc.tone != '' "
            "ORDER BY ni.year, ni.season"
        ).fetchall()
        if not rows:
            return NOT_FOUND
        from collections import defaultdict, Counter
        by_decade: dict[str, Counter] = defaultdict(Counter)
        for r in rows:
            decade = f"{(r['year'] // 10) * 10}s" if r["year"] else "unknown"
            by_decade[decade][r["tone"]] += 1
        lines = []
        for decade in sorted(by_decade):
            top = by_decade[decade].most_common(2)
            lines.append(f"- {decade}: " + ", ".join(f"{t} ({n})" for t, n in top))
        facts = "\n".join(lines)
        kind = "ANTM newsletter tone by decade"

    elif any(k in q for k in _THEME_KEYWORDS):
        rows = conn.execute(
            "SELECT themes FROM semantic_chunk WHERE themes != '[]'"
        ).fetchall()
        if not rows:
            return NOT_FOUND
        from collections import Counter
        theme_counts: Counter = Counter()
        for r in rows:
            for t in _json.loads(r["themes"] or "[]"):
                theme_counts[t] += 1
        facts = "\n".join(
            f"- {theme}: {n} passage(s)" for theme, n in theme_counts.most_common(30))
        kind = "ANTM newsletter recurring themes (by passage frequency)"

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


def _norm_name(name: str | None) -> str:
    if not name:
        return ""
    return " ".join(name.lower().split())


def _merge_facts(base: dict, overlay: dict) -> dict:
    """Merge overlay into base: churches fill missing fields, people union family/events/roles."""
    # churches by normalised name
    base_ch: dict[str, dict] = {_norm_name(c["name"]): copy.deepcopy(c)
                                 for c in base.get("churches", []) if c.get("name")}
    for c in overlay.get("churches", []):
        key = _norm_name(c.get("name", ""))
        if not key:
            continue
        if key in base_ch:
            rec = base_ch[key]
            for f in ("opened", "closed", "status", "city", "region", "country"):
                if not rec.get(f) and c.get(f):
                    rec[f] = c[f]
            seen = {(p.get("url", ""), p.get("excerpt", "")[:30]) for p in rec.get("provenance", [])}
            for p in c.get("provenance", []):
                k = (p.get("url", ""), p.get("excerpt", "")[:30])
                if k not in seen:
                    rec.setdefault("provenance", []).append(p)
                    seen.add(k)
        else:
            base_ch[key] = copy.deepcopy(c)

    # people by normalised name
    base_pp: dict[str, dict] = {_norm_name(p["name"]): copy.deepcopy(p)
                                 for p in base.get("people", []) if p.get("name")}
    for person in overlay.get("people", []):
        key = _norm_name(person.get("name", ""))
        if not key:
            continue
        if key in base_pp:
            rec = base_pp[key]
            # union roles — dedup on (title, church) so same title at different churches is kept
            seen_roles = {(r.get("title", ""), r.get("church", "")) for r in rec.get("roles", [])}
            for r in person.get("roles", []):
                k = (r.get("title", ""), r.get("church", ""))
                if k not in seen_roles:
                    rec.setdefault("roles", []).append(r)
                    seen_roles.add(k)
            # union family
            seen_fam = {(f.get("relation", ""), _norm_name(f.get("person", "")))
                        for f in rec.get("family", [])}
            for f in person.get("family", []):
                k = (f.get("relation", ""), _norm_name(f.get("person", "")))
                if k not in seen_fam:
                    rec.setdefault("family", []).append(f)
                    seen_fam.add(k)
            # union events (dedupe on type+date+normalised church)
            seen_ev = {(e.get("type", ""), e.get("date", ""), _norm_name(e.get("church", "")))
                       for e in rec.get("events", [])}
            for e in person.get("events", []):
                k = (e.get("type", ""), e.get("date", ""), _norm_name(e.get("church", "")))
                if k not in seen_ev:
                    rec.setdefault("events", []).append(e)
                    seen_ev.add(k)
        else:
            base_pp[key] = copy.deepcopy(person)

    return {
        "churches": list(base_ch.values()),
        "people": list(base_pp.values()),
    }


def index_issues(conn: sqlite3.Connection, text_dir: str = "data/newsletters_text") -> int:
    """Scan a newsletters_text directory tree and populate newsletter_issue table.

    Returns the number of issues indexed.
    """
    from src.newsletter import parse_issue  # avoid circular at module level

    root = Path(text_dir)
    if not root.is_dir():
        return 0
    indexed = 0
    for issue_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        issue = parse_issue(issue_dir.name)
        volume, issue_num = None, None
        page1 = issue_dir / "page-01.txt"
        if not page1.exists():
            page1 = issue_dir / "page-1.txt"
        if page1.exists():
            header = page1.read_text(encoding="utf-8", errors="replace")[:400]
            m = _VOL_RE.search(header)
            if m:
                volume, issue_num = int(m.group(1)), int(m.group(2))
        pub_date = f"{issue.season.title()} {issue.year}" if issue.year else issue_dir.name
        conn.execute(
            "INSERT OR REPLACE INTO newsletter_issue"
            "(source_id, stem, season, year, volume, issue_num, pub_date) "
            "VALUES (?,?,?,?,?,?,?)",
            (issue.source_id, issue_dir.name, issue.season or None,
             issue.year, volume, issue_num, pub_date),
        )
        indexed += 1
    conn.commit()
    return indexed


@click.group()
def cli() -> None:
    """ANTM fact store management."""


@cli.command()
@click.argument("facts_json", default="data/facts/facts_merged.json")
def load(facts_json: str) -> None:
    """Load a facts JSON into the SQLite fact store (full rebuild)."""
    data = _json.loads(Path(facts_json).read_text(encoding="utf-8"))
    Path(settings.FACTS_DB).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(settings.FACTS_DB)
    load_from_json(conn, data)
    n_c = conn.execute("SELECT COUNT(*) FROM church").fetchone()[0]
    n_p = conn.execute("SELECT COUNT(*) FROM person").fetchone()[0]
    click.echo(f"loaded {n_c} churches, {n_p} people -> {settings.FACTS_DB}")


@cli.command()
@click.option("--base", default="data/facts/facts.json", show_default=True,
              help="Directory extraction output (base facts)")
@click.option("--overlay", default="data/facts/facts_narrative.json", show_default=True,
              help="Narrative extraction output (overlay facts)")
@click.option("--out", default="data/facts/facts_merged.json", show_default=True,
              help="Merged output path")
def merge(base: str, overlay: str, out: str) -> None:
    """Merge directory facts (base) with narrative facts (overlay) into a unified JSON."""
    base_data = _json.loads(Path(base).read_text(encoding="utf-8"))
    overlay_data = _json.loads(Path(overlay).read_text(encoding="utf-8"))
    merged = _merge_facts(base_data, overlay_data)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(_json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    click.echo(
        f"merged {len(base_data.get('churches', []))} + "
        f"{len(overlay_data.get('churches', []))} -> "
        f"{len(merged['churches'])} churches, "
        f"{len(base_data.get('people', []))} + "
        f"{len(overlay_data.get('people', []))} -> "
        f"{len(merged['people'])} people -> {out}"
    )


@cli.command("load-semantic")
@click.argument("semantic_json", default="data/facts/semantic_chunks.json")
def load_semantic_cmd(semantic_json: str) -> None:
    """Load semantic chunk tags (from extract_semantic tag-chunks) into the fact store."""
    records = _json.loads(Path(semantic_json).read_text(encoding="utf-8"))
    Path(settings.FACTS_DB).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(settings.FACTS_DB)
    n = load_semantic_json(conn, records)
    click.echo(f"loaded {n} semantic chunk tags -> {settings.FACTS_DB}")


@cli.command("index-issues")
@click.option("--text-dir", default="data/newsletters_text", show_default=True,
              help="Cached per-page text root")
def index_issues_cmd(text_dir: str) -> None:
    """Populate newsletter_issue table from OCR'd text directory."""
    Path(settings.FACTS_DB).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(settings.FACTS_DB)
    init_schema(conn)
    n = index_issues(conn, text_dir)
    click.echo(f"indexed {n} newsletter issues -> {settings.FACTS_DB}")


@cli.command("load-narrative-seed")
@click.argument("seed_json", default="data/facts/org_narrative_seed.json")
def load_narrative_seed_cmd(seed_json: str) -> None:
    """Load manually-authored org era and event seed facts into the fact store."""
    data = _json.loads(Path(seed_json).read_text(encoding="utf-8"))
    Path(settings.FACTS_DB).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(settings.FACTS_DB)
    eras, events = load_narrative_seed(conn, data)
    click.echo(f"loaded {eras} eras, {events} org events -> {settings.FACTS_DB}")


@cli.command("load-org-events")
@click.argument("org_json", default="data/facts/org_events.json")
def load_org_events_cmd(org_json: str) -> None:
    """Load corpus-extracted org-level events into the fact store."""
    data = _json.loads(Path(org_json).read_text(encoding="utf-8"))
    Path(settings.FACTS_DB).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(settings.FACTS_DB)
    n = load_org_events_json(conn, data)
    click.echo(f"loaded {n} org events -> {settings.FACTS_DB}")


@cli.command("narrative")
@click.argument("question", nargs=-1, required=True)
def narrative_cmd(question: tuple[str, ...]) -> None:
    """Answer a question about ANTM's organizational narrative arc."""
    q = " ".join(question)
    conn = connect(settings.FACTS_DB)
    init_schema(conn)
    click.echo(answer_narrative(q, conn))


@cli.command("show-eras")
def show_eras_cmd() -> None:
    """Print all org eras and event counts."""
    conn = connect(settings.FACTS_DB)
    init_schema(conn)
    eras = conn.execute(
        "SELECT e.id, e.name, e.year_start, e.year_end, e.summary, "
        "       COUNT(oe.id) AS event_count "
        "FROM org_era e LEFT JOIN org_event oe ON oe.era_id = e.id "
        "GROUP BY e.id ORDER BY e.year_start NULLS FIRST"
    ).fetchall()
    if not eras:
        click.echo("No eras loaded. Run: facts load-narrative-seed")
        return
    for era in eras:
        span = f"{era['year_start'] or '?'}–{era['year_end'] or 'present'}"
        click.echo(f"\n{era['name']} ({span})  [{era['event_count']} events]")
        if era["summary"]:
            click.echo(f"  {era['summary']}")


if __name__ == "__main__":
    cli()
