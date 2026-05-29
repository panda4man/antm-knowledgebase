from src.extract import _normalize, _extract_chunk, _is_directory_chunk, _coerce_roles, _resolve_canonical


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
