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
