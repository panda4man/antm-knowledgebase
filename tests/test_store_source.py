from unittest.mock import MagicMock

from src.store import Store


def _store_with_fake_client():
    store = Store.__new__(Store)  # bypass __init__ (no Qdrant connection)
    store.collection = "test"
    store.client = MagicMock()
    return store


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
