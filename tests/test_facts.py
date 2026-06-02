from src.facts import connect, init_schema, _merge_facts, route, answer_structured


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
    assert len(rows) == 1
    assert (rows[0]["name"], rows[0]["title"]) == ("Norman H. James Sr.", "senior apostle")


from src.facts import route


def test_route_structured_by_keyword():
    assert route("where were all of the ANTM churches located?") == "structured"
    assert route("who are the pastors of the churches?") == "structured"


def test_route_semantic_default():
    # doctrine/teaching keywords now route to structured (Layer 2 semantic_chunk)
    assert route("what doctrines did they teach about baptism?") == "structured"
    # questions with no recognized keywords fall through to semantic
    assert route("tell me about the general vibe of the organization") == "semantic"


def test_route_llm_fallback_when_no_keyword():
    assert route("tell me about Norman", llm_fallback=lambda q: True) == "structured"
    assert route("tell me about Norman", llm_fallback=lambda q: False) == "semantic"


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


def test_answer_structured_roles_branch():
    conn = connect(":memory:")
    load_from_json(conn, _SAMPLE)
    captured = {}

    def fake_chat(messages):
        captured["user"] = messages[-1]["content"]
        return "Norman H. James Sr. is the senior apostle."

    out = answer_structured("who are the pastors and apostles?", conn, chat_fn=fake_chat)
    assert "Norman H. James Sr." in captured["user"]
    assert "senior apostle" in captured["user"]
    # must NOT contain raw location strings (proves roles branch, not locations branch)
    assert "Bridgeville, Pennsylvania, USA" not in captured["user"]
    assert out == "Norman H. James Sr. is the senior apostle."


def test_schema_includes_family_and_event_tables():
    conn = connect(":memory:")
    init_schema(conn)
    names = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert "family_relation" in names
    assert "membership_event" in names


from src.facts import family_relations, person_events, church_dates

_SAMPLE_NARRATIVE = {
    "churches": [
        {"name": "Lakeview Christian Life Church", "city": "Bridgeville",
         "region": "Pennsylvania", "country": "USA", "opened": "1973",
         "provenance": []},
    ],
    "people": [
        {"name": "Norman H. James Sr.",
         "roles": [{"title": "Senior Apostle"}],
         "family": [
             {"relation": "child", "person": "Norman H. James Jr."},
             {"relation": "spouse", "person": "Rebecca A. James"},
         ],
         "events": [
             {"type": "joined", "church": "Lakeview Christian Life Church",
              "date": "1965", "note": "founding pastor"},
         ],
         "provenance": []},
    ],
}


def test_load_populates_family_and_events():
    conn = connect(":memory:")
    load_from_json(conn, _SAMPLE_NARRATIVE)
    fam = family_relations(conn, "Norman H. James Sr.")
    assert len(fam) == 2
    relations = {(r["related_name"], r["relation"]) for r in fam}
    assert ("Norman H. James Jr.", "child") in relations
    assert ("Rebecca A. James", "spouse") in relations
    evts = person_events(conn, "Norman H. James Sr.")
    assert len(evts) == 1
    assert evts[0]["event_type"] == "joined"
    assert evts[0]["date"] == "1965"


def test_load_sets_church_opened_date():
    conn = connect(":memory:")
    load_from_json(conn, _SAMPLE_NARRATIVE)
    row = conn.execute("SELECT opened FROM church WHERE name=?",
                       ("Lakeview Christian Life Church",)).fetchone()
    assert row["opened"] == "1973"


def test_load_from_json_is_idempotent_with_family_and_events():
    conn = connect(":memory:")
    load_from_json(conn, _SAMPLE_NARRATIVE)
    fam_count_1 = conn.execute("SELECT COUNT(*) FROM family_relation").fetchone()[0]
    ev_count_1 = conn.execute("SELECT COUNT(*) FROM membership_event").fetchone()[0]
    load_from_json(conn, _SAMPLE_NARRATIVE)
    fam_count_2 = conn.execute("SELECT COUNT(*) FROM family_relation").fetchone()[0]
    ev_count_2 = conn.execute("SELECT COUNT(*) FROM membership_event").fetchone()[0]
    assert fam_count_1 == fam_count_2
    assert ev_count_1 == ev_count_2


def test_church_dates_returns_dated_churches():
    conn = connect(":memory:")
    load_from_json(conn, _SAMPLE_NARRATIVE)
    dates = church_dates(conn)
    assert len(dates) == 1
    assert dates[0]["name"] == "Lakeview Christian Life Church"
    assert dates[0]["opened"] == "1973"


def test_merge_facts_unions_family_and_events():
    base = {
        "churches": [{"name": "Lakeview Christian Life Church", "city": "Bridgeville",
                      "country": "USA", "provenance": []}],
        "people": [{"name": "Norman H. James Sr.", "roles": [{"title": "Senior Apostle"}],
                    "family": [], "events": [], "provenance": []}],
    }
    overlay = {
        "churches": [{"name": "Lakeview Christian Life Church", "opened": "1973",
                      "provenance": [{"url": "newsletter://spring-2000"}]}],
        "people": [{"name": "Norman H. James Sr.", "roles": [],
                    "family": [{"relation": "child", "person": "Norman H. James Jr."}],
                    "events": [{"type": "joined", "church": "Lakeview Christian Life Church",
                                "date": "1965"}],
                    "provenance": []}],
    }
    merged = _merge_facts(base, overlay)
    ch = next(c for c in merged["churches"]
              if c["name"] == "Lakeview Christian Life Church")
    assert ch["city"] == "Bridgeville"      # base field preserved
    assert ch["opened"] == "1973"           # overlay field merged in
    p = next(p for p in merged["people"] if p["name"] == "Norman H. James Sr.")
    assert {"relation": "child", "person": "Norman H. James Jr."} in p["family"]
    assert any(e["type"] == "joined" for e in p["events"])
    assert {"title": "Senior Apostle"} in p["roles"]   # original role preserved


def test_route_family_keywords():
    assert route("who are the children of Norman James?") == "structured"
    assert route("what is the family tree of the james family?") == "structured"
    assert route("did pastor james have grandchildren?") == "structured"


def test_route_event_keywords():
    assert route("when did lakeview christian life church open?") == "structured"
    assert route("when did someone leave the church?") == "structured"


def test_answer_structured_family_branch():
    conn = connect(":memory:")
    load_from_json(conn, _SAMPLE_NARRATIVE)

    def fake_chat(messages):
        captured_user.append(messages[-1]["content"])
        return "Norman H. James Sr. has child Norman H. James Jr. [1]."

    captured_user = []
    _ = answer_structured("who are the children of Norman James Sr?", conn,
                          chat_fn=fake_chat)
    assert "Norman H. James Jr." in captured_user[0]
    assert "child" in captured_user[0]


def test_answer_structured_event_branch():
    conn = connect(":memory:")
    load_from_json(conn, _SAMPLE_NARRATIVE)

    def fake_chat(messages):
        captured.append(messages[-1]["content"])
        return "Norman joined Lakeview in 1965 [1]."

    captured = []
    _ = answer_structured("when did Norman James join Lakeview?", conn,
                          chat_fn=fake_chat)
    assert "1965" in captured[0]
    assert "joined" in captured[0].lower()


# ── Layer 3: Organizational Narrative ────────────────────────────────────────

from src.facts import load_narrative_seed, answer_narrative

_SEED = {
    "eras": [
        {"name": "Founding Era", "year_start": 1966, "year_end": 1979,
         "summary": "James Sr. founds Wellspring.", "source": "seed"},
        {"name": "2023 Transition", "year_start": 2023, "year_end": None,
         "summary": "Otis ousts the Jameses.", "source": "seed"},
    ],
    "org_events": [
        {"era_name": "Founding Era", "event_type": "association_founding",
         "date": "1966", "date_approx": "~1966",
         "actor": "Norman H. James Sr.", "subject": None, "church_name": None,
         "description": "James Sr. founds Wellspring in Bridgeville PA.",
         "confidence": "seed", "source": "seed", "excerpt": None},
        {"era_name": "2023 Transition", "event_type": "expulsion",
         "date": "2023", "date_approx": "2023",
         "actor": "Christopher D. Otis", "subject": "Norman H. James Sr.",
         "church_name": "Lakeview Christian Life Church",
         "description": "Otis removes the James family from ANTM governance.",
         "confidence": "seed", "source": "seed", "excerpt": None},
    ],
}


def test_schema_includes_org_tables():
    conn = connect(":memory:")
    init_schema(conn)
    names = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert "org_era" in names
    assert "org_event" in names
    assert "org_narrative_provenance" in names


def test_load_narrative_seed_inserts_eras_and_events():
    conn = connect(":memory:")
    init_schema(conn)
    eras, events = load_narrative_seed(conn, _SEED)
    assert eras == 2
    assert events == 2
    assert conn.execute("SELECT COUNT(*) FROM org_era").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM org_event").fetchone()[0] == 2


def test_load_narrative_seed_is_idempotent():
    conn = connect(":memory:")
    init_schema(conn)
    load_narrative_seed(conn, _SEED)
    load_narrative_seed(conn, _SEED)
    assert conn.execute("SELECT COUNT(*) FROM org_era").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM org_event").fetchone()[0] == 2


def test_load_narrative_seed_resolves_church_name():
    conn = connect(":memory:")
    load_from_json(conn, _SAMPLE_NARRATIVE)  # loads Lakeview into church table
    load_narrative_seed(conn, _SEED)
    row = conn.execute(
        "SELECT church_id FROM org_event WHERE actor='Christopher D. Otis'"
    ).fetchone()
    assert row is not None
    assert row["church_id"] is not None  # resolved from "Lakeview Christian Life Church"


def test_load_narrative_seed_era_links_events():
    conn = connect(":memory:")
    init_schema(conn)
    load_narrative_seed(conn, _SEED)
    row = conn.execute(
        "SELECT oe.event_type, era.name AS era_name "
        "FROM org_event oe JOIN org_era era ON era.id = oe.era_id "
        "WHERE oe.actor = 'Norman H. James Sr.'"
    ).fetchone()
    assert row is not None
    assert row["era_name"] == "Founding Era"


def test_answer_narrative_returns_prose_from_seed():
    conn = connect(":memory:")
    init_schema(conn)
    load_narrative_seed(conn, _SEED)
    captured = {}

    def fake_chat(messages):
        captured["user"] = messages[-1]["content"]
        return "ANTM was founded by James Sr. in 1966."

    result = answer_narrative("how was ANTM founded?", conn, chat_fn=fake_chat)
    assert result == "ANTM was founded by James Sr. in 1966."
    # context must include era summaries and event descriptions
    assert "Founding Era" in captured["user"]
    assert "James Sr." in captured["user"] or "Norman" in captured["user"]


def test_answer_narrative_includes_otis_events():
    conn = connect(":memory:")
    init_schema(conn)
    load_narrative_seed(conn, _SEED)
    captured = {}

    def fake_chat(messages):
        captured["user"] = messages[-1]["content"]
        return "In 2023, Otis removed the James family."

    answer_narrative("what happened in 2023?", conn, chat_fn=fake_chat)
    assert "Otis" in captured["user"]
    assert "expulsion" in captured["user"].lower() or "2023" in captured["user"]


def test_answer_narrative_returns_not_found_when_no_data():
    conn = connect(":memory:")
    init_schema(conn)

    def boom(messages):
        raise AssertionError("must not call LLM with no org data")

    result = answer_narrative("what happened in 2023?", conn, chat_fn=boom)
    assert result == "Not found in source material."


def test_route_narrative_keywords():
    assert route("what was the history of ANTM?") == "structured"
    assert route("what happened to the jameses?") == "structured"
    assert route("who is otis?") == "structured"
    assert route("describe the founding era of antm") == "structured"
    assert route("how did antm grow over time?") == "structured"


def test_answer_structured_narrative_branch():
    conn = connect(":memory:")
    init_schema(conn)
    load_narrative_seed(conn, _SEED)
    captured = {}

    def fake_chat(messages):
        captured["user"] = messages[-1]["content"]
        return "ANTM history: ..."

    result = answer_structured("describe the history of ANTM", conn, chat_fn=fake_chat)
    assert result != "Not found in source material."
    assert "Founding Era" in captured["user"]
