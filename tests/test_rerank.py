from src.rerank import RerankClient, _parse_order
from src.store import SearchHit


def _hit(url, chunk_text="", title="", score=1.0):
    return SearchHit(url=url, title=title, chunk_text=chunk_text, score=score)


# --- _parse_order: always returns a full permutation of 1..n ---

def test_parse_order_clean_input():
    assert _parse_order("3,1,2", 3) == [3, 1, 2]


def test_parse_order_appends_missing_in_original_order():
    # model only mentioned 3 and 1; 2 and 4 are appended in their original order
    assert _parse_order("3, 1", 4) == [3, 1, 2, 4]


def test_parse_order_drops_out_of_range_and_dupes():
    # 9 is out of range, second 2 is a dupe; result stays a permutation of 1..3
    assert _parse_order("2, 9, 2, 1", 3) == [2, 1, 3]


def test_parse_order_garbage_is_identity():
    assert _parse_order("no numbers here", 3) == [1, 2, 3]


def test_parse_order_handles_prose_and_brackets():
    # tolerate the model wrapping numbers in brackets or prose
    assert _parse_order("Order: [2] then [3] then [1].", 3) == [2, 3, 1]


# --- RerankClient.rerank: reorders hits by the parsed permutation ---

def test_rerank_reorders_hits(monkeypatch):
    client = RerankClient(url="http://x", model="m")
    hits = [_hit("a"), _hit("b"), _hit("c")]
    # stub the network call: claim c (3) is most relevant, then a (1), then b (2)
    monkeypatch.setattr(client, "_rank_text", lambda q, hs: "3,1,2")
    out = client.rerank("q", hits)
    assert [h.url for h in out] == ["c", "a", "b"]


def test_rerank_short_circuits_for_single_hit(monkeypatch):
    client = RerankClient(url="http://x", model="m")

    def boom(q, hs):
        raise AssertionError("should not call the model for <=1 hit")

    monkeypatch.setattr(client, "_rank_text", boom)
    one = [_hit("a")]
    assert client.rerank("q", one) == one
    assert client.rerank("q", []) == []
