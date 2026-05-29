# Newsletter Ingestion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** OCR scanned *Sword and Trowel* newsletter PDFs (Apple Vision, host-side) into the same Qdrant collection as the website mirror, with per-issue/page citations.

**Architecture:** Two stages mirroring the existing `scrape.sh` (host) + `src.ingest` (container) split. Stage 1 (`scripts/ocr_newsletters.py`, host-only) renders each PDF page with PyMuPDF, uses an embedded text layer when present, otherwise OCRs the rendered image via a self-contained Swift Apple Vision helper, and caches per-page text to `data/newsletters_text/`. Stage 2 (`src/ingest_newsletters.py`, container) reads that cached text and reuses the existing chunk/embed/store pipeline, tagging points with `source="newsletter"`.

**Tech Stack:** Python 3.12 (container) / 3.x host, PyMuPDF (`fitz`), Apple Vision via `swiftc`-compiled helper, Click, Qdrant, Ollama embeddings, pytest.

---

## File Structure

- **Create** `src/newsletter.py` — pure issue-identity parsing (`parse_issue`): `{season}-YYYY` stem → title / source_id / sort key. No I/O.
- **Modify** `src/store.py` — add optional `source` param to `Store.upsert` (default `"site"`), written into point payload. Nothing else changes.
- **Create** `scripts/ocr_newsletters.py` — Stage 1 host script. PDF → per-page text files. OCR engine injected as a callable so the core is testable without Apple Vision.
- **Create** `scripts/vision_ocr.swift` — Swift helper: one image path → recognized text on stdout (Apple Vision `VNRecognizeTextRequest`).
- **Create** `src/ingest_newsletters.py` — Stage 2 container CLI. Cached text tree → chunk → embed → upsert. Core logic factored into an injectable function for testing.
- **Modify** `pyproject.toml` — add `dev` optional-dependency group (`pytest`, `pymupdf`) and pytest config.
- **Modify** `.gitignore` — ignore the compiled Swift binary `scripts/vision_ocr`.
- **Modify** `README.md` — document the newsletter workflow.
- **Create** `tests/test_newsletter.py`, `tests/test_store_source.py`, `tests/test_ocr_newsletters.py`, `tests/test_ingest_newsletters.py`.

**Conventions used across tasks (defined once, referenced below):**
- Issue stem = PDF filename without extension, e.g. `winter-2013`.
- `source_id` = `"newsletter://winter-2013"`.
- Per-page point id input: `point_id(f"{source_id}#p{page:02d}", chunk_index)` — page baked into the id string so each page/chunk is unique and stable; payload `url` stays the clean `source_id`.
- Page title: `f"{issue.title}, p.{page}"` e.g. `"Sword and Trowel — Winter 2013, p.2"`.
- Cached text path: `data/newsletters_text/{stem}/page-NN.txt` (NN = zero-padded 1-based page number).

---

## Task 1: Dev dependencies, pytest config, host venv

**Files:**
- Modify: `pyproject.toml`
- Modify: `.gitignore`
- Create: `conftest.py`

- [ ] **Step 1: Add dev extras and pytest config to `pyproject.toml`**

Append after the `[tool.setuptools]` block:

```toml
[project.optional-dependencies]
dev = [
    "pytest>=8",
    "pymupdf>=1.24",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

PyMuPDF lives here (not in `[project].dependencies`) because Stage 1 runs only on the host; the container image stays slim.

- [ ] **Step 2: Ignore the compiled Swift binary**

Add this line to `.gitignore` (the `.swift` source IS tracked; the compiled binary is a build artifact):

```
scripts/vision_ocr
```

- [ ] **Step 3: Create root `conftest.py` so `scripts/` is importable in tests**

Create `conftest.py` at the project root. Its mere presence makes pytest add the
project root to `sys.path`, so `import scripts.ocr_newsletters` resolves (the
`scripts/` directory is not pip-installed, unlike `src`):

```python
# Presence of this file puts the project root on sys.path for test imports.
```

- [ ] **Step 4: Create the host virtualenv and install**

Run:
```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```
Expected: installs project + pytest + pymupdf. (`.venv/` is already gitignored.)

- [ ] **Step 5: Verify pytest runs (no tests yet)**

Run: `.venv/bin/pytest -q`
Expected: `no tests ran` (exit code 5) — confirms pytest is wired and discovers `tests/`.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .gitignore conftest.py
git commit -m "build: add dev extras (pytest, pymupdf) and pytest config"
```

---

## Task 2: Issue-identity parsing (`src/newsletter.py`)

**Files:**
- Create: `src/newsletter.py`
- Test: `tests/test_newsletter.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_newsletter.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_newsletter.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.newsletter'`.

- [ ] **Step 3: Write the implementation**

Create `src/newsletter.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

SEASON_ORDER = {"winter": 0, "spring": 1, "summer": 2, "fall": 3}
SEASON_ALIASES = {"autumn": "fall"}


@dataclass(frozen=True)
class Issue:
    season: str  # normalized winter/spring/summer/fall, or "" if unknown
    year: int | None
    title: str
    source_id: str
    sort_key: tuple[int, int]


def parse_issue(stem: str) -> Issue:
    """Parse a newsletter filename stem like ``winter-2013`` into an Issue.

    Recognizes ``{season}-YYYY`` (season case-insensitive, ``autumn`` aliased to
    ``fall``). Anything else falls back to using the raw stem as the label.
    """
    raw = stem.strip()
    parts = raw.split("-")
    if len(parts) == 2:
        season_raw, year_raw = parts[0].lower(), parts[1]
        season = SEASON_ALIASES.get(season_raw, season_raw)
        if season in SEASON_ORDER and year_raw.isdigit() and len(year_raw) == 4:
            year = int(year_raw)
            normalized_stem = f"{season}-{year}"
            return Issue(
                season=season,
                year=year,
                title=f"Sword and Trowel — {season.title()} {year}",
                source_id=f"newsletter://{normalized_stem}",
                sort_key=(year, SEASON_ORDER[season]),
            )
    return Issue(
        season="",
        year=None,
        title=f"Sword and Trowel — {raw}",
        source_id=f"newsletter://{raw}",
        sort_key=(0, 99),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_newsletter.py -q`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add src/newsletter.py tests/test_newsletter.py
git commit -m "feat: parse newsletter issue identity from filename stem"
```

---

## Task 3: `source` payload field on `Store.upsert`

**Files:**
- Modify: `src/store.py`
- Test: `tests/test_store_source.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_store_source.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_store_source.py -q`
Expected: FAIL — `TypeError: upsert() got an unexpected keyword argument 'source'`.

- [ ] **Step 3: Modify `Store.upsert`**

In `src/store.py`, change the `upsert` signature and payload. Replace the existing method:

```python
    def upsert(
        self,
        pid: str,
        vector: list[float],
        url: str,
        title: str,
        chunk_text: str,
        content_hash: str,
        chunk_index: int,
    ) -> None:
        point = qm.PointStruct(
            id=pid,
            vector=vector,
            payload={
                "url": url,
                "title": title,
                "chunk_text": chunk_text,
                "content_hash": content_hash,
                "chunk_index": chunk_index,
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        self.client.upsert(collection_name=self.collection, points=[point])
```

with:

```python
    def upsert(
        self,
        pid: str,
        vector: list[float],
        url: str,
        title: str,
        chunk_text: str,
        content_hash: str,
        chunk_index: int,
        source: str = "site",
    ) -> None:
        point = qm.PointStruct(
            id=pid,
            vector=vector,
            payload={
                "url": url,
                "title": title,
                "chunk_text": chunk_text,
                "content_hash": content_hash,
                "chunk_index": chunk_index,
                "source": source,
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        self.client.upsert(collection_name=self.collection, points=[point])
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_store_source.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Run the full suite (no regressions)**

Run: `.venv/bin/pytest -q`
Expected: PASS (Task 2 + Task 3 tests, 7 passed).

- [ ] **Step 6: Commit**

```bash
git add src/store.py tests/test_store_source.py
git commit -m "feat: add source field to stored point payload"
```

---

## Task 4: OCR stage core — PDF page → text (`scripts/ocr_newsletters.py`)

This task builds the testable core: text-layer detection and the render→OCR fallback, with the OCR engine injected as a callable. The real Apple Vision engine is wired in Task 5.

**Files:**
- Create: `scripts/ocr_newsletters.py`
- Test: `tests/test_ocr_newsletters.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_ocr_newsletters.py`:

```python
import fitz  # PyMuPDF

from scripts.ocr_newsletters import extract_or_ocr_page, process_pdf


def _make_pdf(path, page_texts):
    """Build a PDF where each entry in page_texts is one page's text.
    An empty string produces a blank (text-layer-free) page."""
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=14)
    doc.save(str(path))
    doc.close()


def test_uses_text_layer_when_present(tmp_path):
    pdf = tmp_path / "spring-2001.pdf"
    _make_pdf(pdf, ["Hello from the text layer of this newsletter page."])
    doc = fitz.open(str(pdf))
    calls = []

    def fake_ocr(png_path):
        calls.append(png_path)
        return "OCR SHOULD NOT RUN"

    text = extract_or_ocr_page(doc[0], ocr_fn=fake_ocr, min_text_chars=10)
    doc.close()
    assert "text layer" in text
    assert calls == []  # OCR not invoked when a text layer exists


def test_falls_back_to_ocr_on_blank_page(tmp_path):
    pdf = tmp_path / "winter-2013.pdf"
    _make_pdf(pdf, [""])  # blank page, no text layer
    doc = fitz.open(str(pdf))

    def fake_ocr(png_path):
        return "text recovered by ocr"

    text = extract_or_ocr_page(doc[0], ocr_fn=fake_ocr, min_text_chars=10)
    doc.close()
    assert text == "text recovered by ocr"


def test_process_pdf_writes_one_txt_per_page(tmp_path):
    pdf = tmp_path / "summer-2020.pdf"
    _make_pdf(pdf, ["Page one body text here.", "Page two body text here."])
    out_dir = tmp_path / "out"

    n = process_pdf(pdf, out_dir, ocr_fn=lambda p: "unused", min_text_chars=10)

    assert n == 2
    assert (out_dir / "page-01.txt").read_text().strip() == "Page one body text here."
    assert (out_dir / "page-02.txt").read_text().strip() == "Page two body text here."


def test_process_pdf_skips_existing_unless_force(tmp_path):
    pdf = tmp_path / "fall-2009.pdf"
    _make_pdf(pdf, ["Original page text."])
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "page-01.txt").write_text("cached")

    # Without force: existing cache is kept.
    process_pdf(pdf, out_dir, ocr_fn=lambda p: "unused", min_text_chars=10)
    assert (out_dir / "page-01.txt").read_text() == "cached"

    # With force: re-extracted.
    process_pdf(pdf, out_dir, ocr_fn=lambda p: "unused", min_text_chars=10, force=True)
    assert (out_dir / "page-01.txt").read_text().strip() == "Original page text."
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_ocr_newsletters.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'scripts.ocr_newsletters'` (or missing `scripts/__init__.py`).

- [ ] **Step 3: Make `scripts` importable and write the core**

Create `scripts/__init__.py` (empty file):

```python
```

Create `scripts/ocr_newsletters.py` (core functions only for now; CLI added in Task 5):

```python
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable

import fitz  # PyMuPDF

# A function that takes a PNG file path and returns recognized text.
OcrFn = Callable[[str], str]

DEFAULT_MIN_TEXT_CHARS = 50
DEFAULT_DPI = 300


def extract_or_ocr_page(page, ocr_fn: OcrFn, min_text_chars: int = DEFAULT_MIN_TEXT_CHARS) -> str:
    """Return a page's text, preferring an embedded text layer, else OCR.

    If the embedded text layer has at least ``min_text_chars`` non-whitespace
    characters, it is used directly. Otherwise the page is rendered to a PNG and
    passed to ``ocr_fn``.
    """
    layer = page.get_text("text").strip()
    if len("".join(layer.split())) >= min_text_chars:
        return layer

    pix = page.get_pixmap(dpi=DEFAULT_DPI)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        pix.save(tmp.name)
        return ocr_fn(tmp.name).strip()


def process_pdf(
    pdf_path: Path,
    out_dir: Path,
    ocr_fn: OcrFn,
    min_text_chars: int = DEFAULT_MIN_TEXT_CHARS,
    force: bool = False,
) -> int:
    """Extract every page of ``pdf_path`` to ``out_dir/page-NN.txt``.

    Returns the number of pages processed. Existing page files are kept unless
    ``force`` is True.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    try:
        for i, page in enumerate(doc, 1):
            txt_path = out_dir / f"page-{i:02d}.txt"
            if txt_path.exists() and not force:
                continue
            text = extract_or_ocr_page(page, ocr_fn=ocr_fn, min_text_chars=min_text_chars)
            txt_path.write_text(text, encoding="utf-8")
        return doc.page_count
    finally:
        doc.close()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_ocr_newsletters.py -q`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add scripts/__init__.py scripts/ocr_newsletters.py tests/test_ocr_newsletters.py
git commit -m "feat: OCR-stage core — PDF page text extraction with OCR fallback"
```

---

## Task 5: Apple Vision helper + OCR CLI

Wires the real Apple Vision engine and the host CLI on top of Task 4's core. The Vision path is macOS-only and not unit-tested; it is verified manually in Task 7.

**Files:**
- Create: `scripts/vision_ocr.swift`
- Modify: `scripts/ocr_newsletters.py`

- [ ] **Step 1: Write the Swift Vision helper**

Create `scripts/vision_ocr.swift`:

```swift
import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count > 1 else {
    FileHandle.standardError.write("usage: vision_ocr <image-path>\n".data(using: .utf8)!)
    exit(2)
}

let imagePath = CommandLine.arguments[1]
guard let image = NSImage(contentsOfFile: imagePath),
      let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    FileHandle.standardError.write("could not load image: \(imagePath)\n".data(using: .utf8)!)
    exit(3)
}

let request = VNRecognizeTextRequest { request, _ in
    guard let observations = request.results as? [VNRecognizedTextObservation] else { return }
    let lines = observations.compactMap { $0.topCandidates(1).first?.string }
    print(lines.joined(separator: "\n"))
}
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
} catch {
    FileHandle.standardError.write("vision failed: \(error)\n".data(using: .utf8)!)
    exit(4)
}
```

- [ ] **Step 2: Add the Vision engine + CLI to `scripts/ocr_newsletters.py`**

Append to `scripts/ocr_newsletters.py`:

```python
import subprocess

import click

_SCRIPT_DIR = Path(__file__).resolve().parent
_SWIFT_SRC = _SCRIPT_DIR / "vision_ocr.swift"
_SWIFT_BIN = _SCRIPT_DIR / "vision_ocr"


def _ensure_vision_binary() -> Path:
    """Compile the Swift Vision helper on first use (or if the source is newer)."""
    if not _SWIFT_BIN.exists() or _SWIFT_SRC.stat().st_mtime > _SWIFT_BIN.stat().st_mtime:
        subprocess.run(
            ["swiftc", "-O", str(_SWIFT_SRC), "-o", str(_SWIFT_BIN)],
            check=True,
        )
    return _SWIFT_BIN


def apple_vision_ocr(png_path: str) -> str:
    """OCR a single PNG using the compiled Apple Vision helper (macOS only)."""
    binary = _ensure_vision_binary()
    result = subprocess.run(
        [str(binary), png_path],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


@click.command()
@click.option(
    "--pdf-dir",
    default="sword-and-trowel",
    help="Directory of newsletter PDFs (default: sword-and-trowel)",
)
@click.option(
    "--out-dir",
    default="data/newsletters_text",
    help="Where to write per-page text (default: data/newsletters_text)",
)
@click.option("--force", is_flag=True, help="Re-OCR pages even if cached text exists")
def main(pdf_dir: str, out_dir: str, force: bool) -> None:
    """Stage 1 (host): OCR newsletter PDFs into cached per-page text files."""
    pdf_root = Path(pdf_dir).resolve()
    out_root = Path(out_dir).resolve()
    if not pdf_root.is_dir():
        raise SystemExit(f"pdf dir not found: {pdf_root}")

    pdfs = sorted(pdf_root.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"no .pdf files in {pdf_root}")

    total_pages = 0
    for pdf in pdfs:
        stem = pdf.stem
        issue_out = out_root / stem
        click.echo(f"[{stem}] processing {pdf.name} ...", err=True)
        pages = process_pdf(pdf, issue_out, ocr_fn=apple_vision_ocr, force=force)
        total_pages += pages
        click.echo(f"[{stem}] {pages} pages -> {issue_out}", err=True)

    click.echo(f"done: {len(pdfs)} issues, {total_pages} pages")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Verify the existing core tests still pass**

Run: `.venv/bin/pytest tests/test_ocr_newsletters.py -q`
Expected: PASS (4 passed) — the new CLI/Vision code is additive and unused by the tests.

- [ ] **Step 4: Compile the Swift helper (smoke check the toolchain)**

Run: `swiftc -O scripts/vision_ocr.swift -o scripts/vision_ocr && echo OK`
Expected: `OK` (binary builds; it is gitignored).

- [ ] **Step 5: Commit**

```bash
git add scripts/vision_ocr.swift scripts/ocr_newsletters.py
git commit -m "feat: Apple Vision OCR engine and host OCR CLI"
```

---

## Task 6: Ingest stage (`src/ingest_newsletters.py`)

**Files:**
- Create: `src/ingest_newsletters.py`
- Test: `tests/test_ingest_newsletters.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_ingest_newsletters.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_ingest_newsletters.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.ingest_newsletters'`.

- [ ] **Step 3: Write the implementation**

Create `src/ingest_newsletters.py`:

```python
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import click

from src.chunk import chunk_text
from src.config import settings
from src.embed import EmbedClient, EmbeddingError
from src.newsletter import parse_issue
from src.store import Store, point_id

_PAGE_RE = re.compile(r"page-(\d+)\.txt$")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _page_number(path: Path) -> int | None:
    m = _PAGE_RE.search(path.name)
    return int(m.group(1)) if m else None


def ingest_text_tree(root, store, embedder, size: int, overlap: int) -> dict:
    """Ingest a ``data/newsletters_text`` tree into ``store``.

    ``root`` contains one subdirectory per issue (named by PDF stem), each holding
    ``page-NN.txt`` files. ``store`` and ``embedder`` are injected so this is
    testable without Qdrant/Ollama. Returns count totals.
    """
    root = Path(root)
    counts = {"new": 0, "skipped": 0, "pages": 0, "chunks": 0}

    for issue_dir in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        issue = parse_issue(issue_dir.name)
        page_files = sorted(
            (p for p in issue_dir.glob("page-*.txt") if _page_number(p) is not None),
            key=lambda p: _page_number(p),
        )
        for page_path in page_files:
            page = _page_number(page_path)
            text = page_path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            counts["pages"] += 1
            chunks = chunk_text(text, size=size, overlap=overlap)
            pid_url = f"{issue.source_id}#p{page:02d}"
            page_title = f"{issue.title}, p.{page}"
            for c in chunks:
                counts["chunks"] += 1
                pid = point_id(pid_url, c.chunk_index)
                ch_hash = _sha256(c.text)
                if store.existing_hash(pid) == ch_hash:
                    counts["skipped"] += 1
                    continue
                vec = embedder.embed(c.text)
                store.upsert(
                    pid=pid,
                    vector=vec,
                    url=issue.source_id,
                    title=page_title,
                    chunk_text=c.text,
                    content_hash=ch_hash,
                    chunk_index=c.chunk_index,
                    source="newsletter",
                )
                counts["new"] += 1

    return counts


@click.command()
@click.option(
    "--text-dir",
    default=None,
    help="Cached per-page text root (default: data/newsletters_text)",
)
def main(text_dir: str | None) -> None:
    """Stage 2 (container): ingest cached newsletter text into Qdrant."""
    root = Path(text_dir or "data/newsletters_text").resolve()
    if not root.is_dir():
        click.echo(
            f"text dir not found: {root}\nRun scripts/ocr_newsletters.py on the host first.",
            err=True,
        )
        sys.exit(1)

    store = Store()
    store.ensure_collection()

    try:
        with EmbedClient() as embedder:
            counts = ingest_text_tree(
                root,
                store,
                embedder,
                size=settings.CHUNK_SIZE_TOKENS,
                overlap=settings.CHUNK_OVERLAP_TOKENS,
            )
    except EmbeddingError as e:
        click.echo(f"[embed-fail] {e}", err=True)
        sys.exit(1)

    click.echo(
        f"pages={counts['pages']} chunks={counts['chunks']} "
        f"new={counts['new']} skipped={counts['skipped']}"
    )
    click.echo(f"collection={settings.QDRANT_COLLECTION} total_points={store.count()}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_ingest_newsletters.py -q`
Expected: PASS (4 passed).

- [ ] **Step 5: Run the full suite**

Run: `.venv/bin/pytest -q`
Expected: PASS (all tasks' tests, 15 passed).

- [ ] **Step 6: Commit**

```bash
git add src/ingest_newsletters.py tests/test_ingest_newsletters.py
git commit -m "feat: ingest cached newsletter text into Qdrant with page citations"
```

---

## Task 7: Docs + end-to-end verification on the real issue

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Document the newsletter workflow in `README.md`**

Add a new section after the `## Re-ingest` section:

````markdown
## Newsletters (Sword and Trowel)

Second source: scanned newsletter PDFs in `sword-and-trowel/`, named
`{season}-YYYY.pdf` (e.g. `winter-2013.pdf`). OCR runs on the host (Apple
Vision, macOS-only); ingest runs in the container into the same `wellspring`
collection, tagged `source=newsletter`.

```bash
# 0. One-time host setup
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'

# 1. OCR PDFs -> cached per-page text (host; needs macOS + swiftc)
.venv/bin/python -m scripts.ocr_newsletters

# 2. Ingest cached text into Qdrant (container)
docker compose run --rm app python -m src.ingest_newsletters

# 3. Query as usual — answers now cite newsletter issues + pages
docker compose run --rm app python -m src.query "What did the Winter 2013 issue say?"
```

Re-run safely: OCR skips pages already cached (use `--force` to redo), and
ingest skips chunks whose text is unchanged.
````

- [ ] **Step 2: Run Stage 1 on the real sample issue**

Run: `.venv/bin/python -m scripts.ocr_newsletters`
Expected: processes `sword-and-trowel/winter-2013.pdf`, prints `done: 1 issues, N pages`, and creates `data/newsletters_text/winter-2013/page-01.txt` … Spot-check one file:

Run: `head -5 data/newsletters_text/winter-2013/page-01.txt`
Expected: readable newsletter text (confirms OCR quality on a real scan).

- [ ] **Step 3: Run Stage 2 against live Qdrant + Ollama**

Run:
```bash
docker compose up -d qdrant
docker compose run --rm app python -m src.ingest_newsletters
```
Expected: `pages=N chunks=M new=M skipped=0` and `total_points=` increases.

- [ ] **Step 4: Verify a query cites the newsletter**

Run: `docker compose run --rm app python -m src.query "What is in the Winter 2013 newsletter?"`
Expected: an answer whose References section lists `Sword and Trowel — Winter 2013, p.N` with a `newsletter://winter-2013` url.

- [ ] **Step 5: Re-run ingest to confirm dedup**

Run: `docker compose run --rm app python -m src.ingest_newsletters`
Expected: `new=0 skipped=M` (all chunks unchanged).

- [ ] **Step 6: Commit**

```bash
git add README.md
git commit -m "docs: document newsletter OCR + ingest workflow"
```

---

## Notes / Known Limitations

- **Column ordering:** Apple Vision returns text observations roughly top-to-bottom across the full page width. Multi-column newsletter layouts may interleave columns in the OCR output. Because retrieval is fuzzy chunk-level semantic search, mild ordering scramble is tolerable. If retrieval quality suffers, add column segmentation in `scripts/ocr_newsletters.py` (out of scope here — YAGNI).
- **Apple Vision is macOS-only.** Stage 1 cannot run in the Linux container; that is why OCR is a separate host step feeding cached text files, exactly as `scrape.sh` feeds the HTML mirror.
- **`query.py` is unchanged.** Citations already surface `title` + `url`, which now carry the issue/page and `newsletter://` id. Surfacing the `source` field more prominently is a future nicety, not required for correctness.
