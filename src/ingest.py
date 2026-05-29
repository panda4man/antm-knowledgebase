from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import click

from src.chunk import chunk_text
from src.clean import normalize_text
from src.config import settings
from src.embed import EmbedClient, EmbeddingError
from src.parse import parse_html_file
from src.store import Store, point_id


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@click.command()
@click.option("--site-dir", default=None, help="HTML mirror root (default: settings.SITE_DIR)")
@click.option("--limit", type=int, default=None, help="Stop after N HTML files (debug)")
def main(site_dir: str | None, limit: int | None) -> None:
    """Ingest a wget-mirrored HTML tree into Qdrant."""
    root = Path(site_dir or settings.SITE_DIR).resolve()
    if not root.is_dir():
        click.echo(f"site dir not found: {root}", err=True)
        sys.exit(1)

    store = Store()
    store.ensure_collection()

    html_files = sorted(root.rglob("*.html"))
    if limit:
        html_files = html_files[:limit]
    if not html_files:
        click.echo(f"no .html files under {root}", err=True)
        sys.exit(1)

    pages = 0
    chunks_total = 0
    new = 0
    skipped = 0
    failed = 0

    with EmbedClient() as embedder:
        for i, html_path in enumerate(html_files, 1):
            try:
                parsed = parse_html_file(html_path, root)
            except Exception as e:
                click.echo(f"[parse-fail] {html_path}: {e}", err=True)
                failed += 1
                continue
            if parsed is None:
                continue
            pages += 1

            try:
                chunks = chunk_text(
                    normalize_text(parsed.text),
                    size=settings.CHUNK_SIZE_TOKENS,
                    overlap=settings.CHUNK_OVERLAP_TOKENS,
                )
            except Exception as e:
                click.echo(f"[chunk-fail] {parsed.url}: {e}", err=True)
                failed += 1
                continue

            for c in chunks:
                chunks_total += 1
                pid = point_id(parsed.url, c.chunk_index)
                ch_hash = _sha256(c.text)
                if store.existing_hash(pid) == ch_hash:
                    skipped += 1
                    continue
                try:
                    vec = embedder.embed(c.text)
                except EmbeddingError as e:
                    click.echo(f"[embed-fail] {parsed.url} chunk {c.chunk_index}: {e}", err=True)
                    failed += 1
                    continue
                store.upsert(
                    pid=pid,
                    vector=vec,
                    url=parsed.url,
                    title=parsed.title,
                    chunk_text=c.text,
                    content_hash=ch_hash,
                    chunk_index=c.chunk_index,
                )
                new += 1

            if i % 10 == 0:
                click.echo(
                    f"  progress: {i}/{len(html_files)} pages "
                    f"(new={new} skipped={skipped} failed={failed})",
                    err=True,
                )

    click.echo(
        f"pages={pages} chunks={chunks_total} new={new} skipped={skipped} failed={failed}"
    )
    click.echo(f"collection={settings.QDRANT_COLLECTION} total_points={store.count()}")


if __name__ == "__main__":
    main()
