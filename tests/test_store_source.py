from types import SimpleNamespace
from unittest.mock import MagicMock

from src.store import Store


def _store_with_fake_client():
    store = Store.__new__(Store)  # bypass __init__ (no Qdrant connection)
    store.collection = "test"
    store.client = MagicMock()
    store._idf = {}  # pre-seed IDF cache so search() skips the Qdrant scroll
    return store


def _search_filter(store, source):
    """Run search with no real hits and return the filter applied to the prefetch.

    Hybrid retrieval applies the source filter inside each Prefetch (dense +
    optional sparse), not as a top-level query_filter. With an empty IDF cache
    the query has no usable lexical terms, so only the dense prefetch is built.
    """
    store.client.query_points.return_value = SimpleNamespace(points=[])
    store.search([0.1, 0.2], "loyalty covenant question", top_k=3, source=source)
    prefetch = store.client.query_points.call_args.kwargs["prefetch"]
    return prefetch[0].filter


def test_search_without_source_has_no_filter():
    store = _store_with_fake_client()
    assert _search_filter(store, None) is None


def test_search_newsletter_source_filters_exact_match():
    store = _store_with_fake_client()
    qf = _search_filter(store, "newsletter")
    assert qf is not None
    assert qf.must is not None and len(qf.must) == 1
    cond = qf.must[0]
    assert cond.key == "source"
    assert cond.match.value == "newsletter"


def test_search_site_source_also_matches_legacy_missing_field():
    # Site points ingested before the `source` field existed have no source key;
    # a "site" filter must still include them (match value OR is_empty).
    store = _store_with_fake_client()
    qf = _search_filter(store, "site")
    assert qf is not None
    assert qf.should is not None and len(qf.should) == 2
    match_conds = [c for c in qf.should if getattr(c, "match", None) is not None]
    empty_conds = [c for c in qf.should if getattr(c, "is_empty", None) is not None]
    assert len(match_conds) == 1 and match_conds[0].key == "source"
    assert match_conds[0].match.value == "site"
    assert len(empty_conds) == 1 and empty_conds[0].is_empty.key == "source"


def test_upsert_defaults_source_to_site():
    store = _store_with_fake_client()
    store.upsert(
        pid="p1",
        vector=[0.1, 0.2],
        url="https://example.com/",
        title="Example",
        chunk_text="hello",
        content_hash="abc",
        chunk_index=0,
    )
    point = store.client.upsert.call_args.kwargs["points"][0]
    assert point.payload["source"] == "site"


def test_upsert_records_explicit_source():
    store = _store_with_fake_client()
    store.upsert(
        pid="p2",
        vector=[0.1, 0.2],
        url="newsletter://winter-2013",
        title="Sword and Trowel — Winter 2013, p.2",
        chunk_text="hello",
        content_hash="abc",
        chunk_index=0,
        source="newsletter",
    )
    point = store.client.upsert.call_args.kwargs["points"][0]
    assert point.payload["source"] == "newsletter"
    assert point.payload["url"] == "newsletter://winter-2013"
