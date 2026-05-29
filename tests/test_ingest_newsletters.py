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
    assert counts == {"new": 0, "skipped": 0, "pages": 0, "chunks": 0, "failed": 0}


def test_embed_failure_is_counted_and_does_not_abort_run(tmp_path):
    from src.embed import EmbeddingError

    class FlakyEmbedder:
        """Fails embedding the first chunk, succeeds afterward."""

        def __init__(self):
            self.calls = 0

        def embed(self, text):
            self.calls += 1
            if self.calls == 1:
                raise EmbeddingError("simulated transient failure")
            return [0.0, 1.0]

    _write_issue(tmp_path, "spring-2014", ["First page body.", "Second page body."])
    store = FakeStore()

    counts = ingest_text_tree(tmp_path, store, FlakyEmbedder(), size=500, overlap=50)

    # First chunk failed; the run continued and ingested the second page.
    assert counts["failed"] == 1
    assert counts["new"] == 1
    assert len(store.upserts) == 1
    assert store.upserts[0]["title"] == "Sword and Trowel — Spring 2014, p.2"


def test_empty_page_is_skipped_without_inflating_counts(tmp_path):
    # Middle page is blank/whitespace — it must not be counted or upserted.
    _write_issue(tmp_path, "summer-2018", ["Real first page.", "   \n  ", "Real third page."])
    store = FakeStore()

    counts = ingest_text_tree(tmp_path, store, FakeEmbedder(), size=500, overlap=50)

    assert counts["pages"] == 2
    assert counts["new"] == 2
    # Only the two non-empty pages produced points.
    assert sorted(u["title"] for u in store.upserts) == [
        "Sword and Trowel — Summer 2018, p.1",
        "Sword and Trowel — Summer 2018, p.3",
    ]


def test_pages_processed_in_numeric_not_lexical_order(tmp_path):
    # 12 pages: lexical order would put page-10/11/12 before page-2.
    pages = [f"Body text for page {i}." for i in range(1, 13)]
    _write_issue(tmp_path, "winter-2005", pages)
    store = FakeStore()

    ingest_text_tree(tmp_path, store, FakeEmbedder(), size=500, overlap=50)

    # upserts are appended in processing order; titles must ascend numerically.
    seen_pages = [int(u["title"].rsplit("p.", 1)[1]) for u in store.upserts]
    assert seen_pages == list(range(1, 13))
