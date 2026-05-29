from src.extract import _normalize, _extract_chunk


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
