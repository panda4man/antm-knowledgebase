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
