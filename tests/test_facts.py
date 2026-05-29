from src.facts import connect, init_schema


def test_init_schema_creates_tables():
    conn = connect(":memory:")
    init_schema(conn)
    names = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert {"church", "person", "role", "provenance"} <= names
