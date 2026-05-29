from src.ingest_newsletters import ingest_text_tree
from src.store import point_id


class FakeEmbedder:
    def embed(self, text: str) -> list[float]:
        return [0.0, 1.0]


class FakeStore:
    def __init__(self, existing=None):
        self.existing = existing or {}  # pid -> content_hash
        self.upserts = []  # list of kwargs dicts

    def existing_hash(self, pid):
        return self.existing.get(pid)

    def upsert(self, **kwargs):
        self.upserts.append(kwargs)


def _write_issue(root, stem, pages):
    issue_dir = root / stem
    issue_dir.mkdir(parents=True)
    for i, text in enumerate(pages, 1):
        (issue_dir / f"page-{i:02d}.txt").write_text(text, encoding="utf-8")


def test_ingests_pages_with_newsletter_source_and_page_titles(tmp_path):
    _write_issue(tmp_path, "winter-2013", ["First page body text.", "Second page body text."])
    store = FakeStore()

    counts = ingest_text_tree(tmp_path, store, FakeEmbedder(), size=500, overlap=50)

    assert counts["new"] == 2  # one chunk per short page
    assert {u["source"] for u in store.upserts} == {"newsletter"}
    assert {u["url"] for u in store.upserts} == {"newsletter://winter-2013"}
    titles = sorted(u["title"] for u in store.upserts)
    assert titles == [
        "Sword and Trowel — Winter 2013, p.1",
        "Sword and Trowel — Winter 2013, p.2",
    ]


def test_point_id_encodes_page_and_chunk(tmp_path):
    _write_issue(tmp_path, "spring-2001", ["Only page text."])
    store = FakeStore()

    ingest_text_tree(tmp_path, store, FakeEmbedder(), size=500, overlap=50)

    expected_pid = point_id("newsletter://spring-2001#p01", 0)
    assert store.upserts[0]["pid"] == expected_pid


def test_unchanged_content_is_skipped(tmp_path):
    import hashlib

    _write_issue(tmp_path, "fall-2009", ["Stable page text."])
    pid = point_id("newsletter://fall-2009#p01", 0)
    content_hash = hashlib.sha256("Stable page text.".encode("utf-8")).hexdigest()
    store = FakeStore(existing={pid: content_hash})

    counts = ingest_text_tree(tmp_path, store, FakeEmbedder(), size=500, overlap=50)

    assert counts["new"] == 0
    assert counts["skipped"] == 1
    assert store.upserts == []


def test_empty_text_tree_returns_zero_counts(tmp_path):
    store = FakeStore()
    counts = ingest_text_tree(tmp_path, store, FakeEmbedder(), size=500, overlap=50)
    assert counts == {"new": 0, "skipped": 0, "pages": 0, "chunks": 0}
