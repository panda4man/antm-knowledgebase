from src.newsletter import Issue, parse_issue


def test_structured_season_year():
    iss = parse_issue("winter-2013")
    assert iss.season == "winter"
    assert iss.year == 2013
    assert iss.title == "Sword and Trowel — Winter 2013"
    assert iss.source_id == "newsletter://winter-2013"
    assert iss.sort_key == (2013, 0)


def test_autumn_aliases_to_fall():
    iss = parse_issue("autumn-2009")
    assert iss.season == "fall"
    assert iss.title == "Sword and Trowel — Fall 2009"
    # source_id preserves the normalized season for a stable id
    assert iss.source_id == "newsletter://fall-2009"
    assert iss.sort_key == (2009, 3)


def test_case_insensitive():
    iss = parse_issue("Summer-2020")
    assert iss.season == "summer"
    assert iss.year == 2020
    assert iss.sort_key == (2020, 2)


def test_malformed_falls_back_to_raw_stem():
    iss = parse_issue("special-edition")
    assert iss.season == ""
    assert iss.year is None
    assert iss.title == "Sword and Trowel — special-edition"
    assert iss.source_id == "newsletter://special-edition"
    # unknown issues sort last
    assert iss.sort_key == (0, 99)


def test_issue_is_frozen():
    iss = parse_issue("spring-2001")
    try:
        iss.season = "winter"  # type: ignore[misc]
        assert False, "Issue should be frozen"
    except AttributeError:
        pass
