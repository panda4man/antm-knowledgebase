from src.facts import connect, init_schema


def test_init_schema_creates_tables():
    conn = connect(":memory:")
    init_schema(conn)
    names = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert {"church", "person", "role", "provenance"} <= names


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
