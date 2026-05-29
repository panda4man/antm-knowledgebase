from src.config import settings
from src.query import retrieve
from src.store import SearchHit


def _hit(url):
    return SearchHit(url=url, title="", chunk_text="", score=1.0)


class FakeEmbedder:
    def embed(self, q):
        return [0.0]


class FakeStore:
    def __init__(self):
        self.last_top_k = None

    def search(self, vec, q, top_k, source=None):
        self.last_top_k = top_k
        return [_hit(str(i)) for i in range(top_k)]


class FakeRerank:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def rerank(self, q, hits):
        return list(reversed(hits))


def test_retrieve_plain_when_disabled(monkeypatch):
    monkeypatch.setattr(settings, "RERANK_ENABLED", False)
    store = FakeStore()
    hits = retrieve(store, FakeEmbedder(), "q", top_k=3)
    assert store.last_top_k == 3                       # no wider pool fetched
    assert [h.url for h in hits] == ["0", "1", "2"]    # order untouched


def test_retrieve_reranks_pool_and_trims_when_enabled(monkeypatch):
    monkeypatch.setattr(settings, "RERANK_ENABLED", True)
    monkeypatch.setattr(settings, "RERANK_CANDIDATES", 10)
    monkeypatch.setattr("src.rerank.RerankClient", FakeRerank)
    store = FakeStore()
    hits = retrieve(store, FakeEmbedder(), "q", top_k=3)
    assert store.last_top_k == 10                      # wider candidate pool fetched
    # FakeRerank reverses 0..9 -> 9..0, then trimmed to top_k=3
    assert [h.url for h in hits] == ["9", "8", "7"]
