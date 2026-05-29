from __future__ import annotations

import json as _json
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
"""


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


_STRUCT_KEYWORDS = (
    "church", "churches", "located", "location", "where are", "where were",
    "pastor", "elder", "bishop", "apostle", "hierarchy", "directory",
    "who leads", "who led", "role", "roles", "members", "member churches",
    "leader", "leaders", "officer", "officers", "who ran",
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

_ROLE_KEYWORDS = ("pastor", "elder", "bishop", "apostle", "hierarchy",
                  "role", "roles", "who leads", "who led",
                  "leader", "leaders", "officer", "officers", "who ran")

_STRUCT_ANSWER_SYSTEM = (
    "You answer using ONLY the facts listed below, which were extracted from the "
    "ANTM church records. List them clearly. If the facts do not address the "
    f'question, reply exactly: "{NOT_FOUND}" Do not use outside knowledge.'
)


def _default_chat(messages: list[dict]) -> str:
    from src.query import _chat_once  # lazy import: query.py imports facts.py (router wiring), so a top-level import here would be circular
    return _chat_once(messages)


def answer_structured(question: str, conn: sqlite3.Connection, chat_fn: Callable[[list[dict]], str] | None = None) -> str:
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
