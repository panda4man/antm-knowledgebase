import json

from src.extract import _normalize, _extract_chunk, _is_directory_chunk, _coerce_roles, _resolve_canonical, _postclean


def test_normalize_drops_junk_and_placeholders():
    candidates = [
        {"churches": [
            # junk name — should be dropped entirely
            {"name": "ANTM churches", "country": "USA",
             "_prov": {"url": "newsletter://x"}},
            # placeholder region — church kept, but region should be None
            {"name": "Yokohama Church", "city": "Yokohama",
             "region": "Not specified", "country": "Japan",
             "_prov": {"url": "newsletter://x"}},
            # valid church — must survive unchanged
            {"name": "Bridgeville Community Church", "city": "Bridgeville",
             "region": "Pennsylvania", "country": "USA",
             "_prov": {"url": "newsletter://x"}},
        ]},
    ]
    out = _normalize(candidates)
    names = {c["name"] for c in out["churches"]}

    # junk name dropped
    assert "ANTM churches" not in names

    # valid churches present
    assert "Yokohama Church" in names
    assert "Bridgeville Community Church" in names

    # placeholder region cleaned to None
    yoko = next(c for c in out["churches"] if c["name"] == "Yokohama Church")
    assert yoko["region"] is None
    assert yoko["city"] == "Yokohama"
    assert yoko["country"] == "Japan"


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


def test_is_directory_chunk():
    assert _is_directory_chunk(
        "Current Member Churches Include: Lakeview Christian Life Church, Bridgeville, PA"
    ) is True
    assert _is_directory_chunk(
        "a narrative paragraph about a visit to a local congregation"
    ) is False


def test_coerce_roles_handles_strings_and_dicts():
    result = _coerce_roles(["Senior Apostle", {"title": "Elder"}, {"church": "X"}])
    assert result == [{"title": "Senior Apostle"}, {"title": "Elder"}]


def test_resolve_canonical_parses_model_output():
    stub_output = {
        "churches": [{"name": "Lakeview Christian Life Church", "city": "Bridgeville",
                      "region": "Pennsylvania", "country": "USA"}],
        "people": [],
    }

    def stub_chat_json(text, system=None):
        return stub_output

    facts = {"churches": [{"name": "lakeview christian life church"}], "people": []}
    result = _resolve_canonical(facts, stub_chat_json)
    assert result["churches"][0]["name"] == "Lakeview Christian Life Church"
    assert result["churches"][0]["country"] == "USA"
    assert result["people"] == []


def test_resolve_canonical_strips_provenance_from_payload():
    """The payload sent to the model must not contain 'excerpt' or 'provenance' keys."""
    captured = {}

    def stub_chat_json(text, system=None):
        captured["payload"] = text
        return {
            "churches": [{"name": "Hope Community Church", "city": "Denver",
                          "region": "Colorado", "country": "USA"}],
            "people": [],
        }

    facts = {
        "churches": [{
            "name": "Hope Community Church",
            "city": "Denver",
            "region": "Colorado",
            "country": "USA",
            "status": None,
            "provenance": [{"url": "newsletter://2020", "excerpt": "Hope Community Church..."}],
        }],
        "people": [],
    }
    result = _resolve_canonical(facts, stub_chat_json)

    payload_str = captured["payload"]
    assert "excerpt" not in payload_str, "excerpt must not appear in the payload sent to LLM"
    assert "provenance" not in payload_str, "provenance must not appear in the payload sent to LLM"
    # canonical church still comes back
    assert result["churches"][0]["name"] == "Hope Community Church"


def test_resolve_canonical_keeps_candidates_when_model_returns_empty():
    """If the model returns empty churches+people but input had records, return input unchanged."""
    def stub_chat_json(text, system=None):
        return {"churches": [], "people": []}

    facts = {
        "churches": [{"name": "Riverside Fellowship", "city": "Austin",
                      "region": "Texas", "country": "USA", "provenance": []}],
        "people": [],
    }
    result = _resolve_canonical(facts, stub_chat_json)

    assert len(result["churches"]) == 1, "original church must be preserved when model returns empty"
    assert result["churches"][0]["name"] == "Riverside Fellowship"


def test_postclean_nulls_region_equal_country():
    facts = {
        "churches": [{"name": "X", "region": "Brazil", "country": "Brazil"}],
        "people": [],
    }
    result = _postclean(facts)
    church = result["churches"][0]
    assert church["region"] is None
    assert church["country"] == "Brazil"


def test_postclean_dedupes_churches_by_name():
    facts = {
        "churches": [
            {"name": "Grace Church", "city": "São Paulo", "provenance": [{"url": "u1"}]},
            {"name": "grace church", "region": "SP", "provenance": [{"url": "u2"}]},
        ],
        "people": [],
    }
    result = _postclean(facts)
    assert len(result["churches"]) == 1
    church = result["churches"][0]
    assert church["city"] == "São Paulo"
    assert church["region"] == "SP"
    urls = {p["url"] for p in church["provenance"]}
    assert urls == {"u1", "u2"}


def test_postclean_dedupes_people_and_drops_empty_titles():
    facts = {
        "churches": [],
        "people": [
            {"name": "John Doe", "roles": ["Elder", {"title": ""}], "provenance": []},
            {"name": "John Doe", "roles": [{"title": "Pastor"}], "provenance": []},
        ],
    }
    result = _postclean(facts)
    assert len(result["people"]) == 1
    person = result["people"][0]
    titles = [r["title"] for r in person["roles"]]
    assert titles == ["Elder", "Pastor"]


def test_resolve_canonical_reattaches_provenance():
    """Provenance from candidate records must be re-attached to the resolved canonical records."""
    def stub_chat_json(text, system=None):
        return {
            "churches": [{"name": "Lakeview Christian Life Church", "city": "Bridgeville",
                          "region": "Pennsylvania", "country": "USA"}],
            "people": [],
        }

    facts = {
        "churches": [{
            "name": "Lakeview Christian Life Church",
            "city": "Bridgeville",
            "region": "Pennsylvania",
            "country": "USA",
            "provenance": [{"url": "u1"}],
        }],
        "people": [],
    }
    result = _resolve_canonical(facts, stub_chat_json)

    assert len(result["churches"]) == 1
    church = result["churches"][0]
    assert {"url": "u1"} in church.get("provenance", []), \
        "provenance from candidate must be re-attached to the canonical record"


from src.extract import _is_narrative_chunk


def test_is_narrative_chunk():
    assert _is_narrative_chunk(
        "Norman James Jr. is the son of Norman and Rebecca. He grew up in Bridgeville.")
    assert _is_narrative_chunk(
        "Pastor Eric James left the church in 2005 to plant a new congregation.")
    assert not _is_narrative_chunk(
        "Current Member Churches Include: Lakeview Christian Life Church Bridgeville.")
    assert not _is_narrative_chunk(
        "Periodical postage rates paid at Pittsburgh PA and additional mailing offices.")
