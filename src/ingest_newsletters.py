from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import click

from src.chunk import chunk_text
from src.clean import normalize_text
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
    counts = {"new": 0, "skipped": 0, "pages": 0, "chunks": 0, "failed": 0}

    for issue_dir in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        issue = parse_issue(issue_dir.name)
        page_files = sorted(
            (p for p in issue_dir.glob("page-*.txt") if _page_number(p) is not None),
            key=lambda p: _page_number(p),
        )
        for page_path in page_files:
            page = _page_number(page_path)
            text = normalize_text(page_path.read_text(encoding="utf-8"))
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
                try:
                    vec = embedder.embed(c.text)
                except EmbeddingError:
                    # Match src/ingest.py: skip this chunk, keep going. The embed
                    # client already retries; dedup lets a re-run resume the rest.
                    counts["failed"] += 1
                    continue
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

    with EmbedClient() as embedder:
        counts = ingest_text_tree(
            root,
            store,
            embedder,
            size=settings.CHUNK_SIZE_TOKENS,
            overlap=settings.CHUNK_OVERLAP_TOKENS,
        )

    click.echo(
        f"pages={counts['pages']} chunks={counts['chunks']} "
        f"new={counts['new']} skipped={counts['skipped']} failed={counts['failed']}"
    )
    click.echo(f"collection={settings.QDRANT_COLLECTION} total_points={store.count()}")


if __name__ == "__main__":
    main()
