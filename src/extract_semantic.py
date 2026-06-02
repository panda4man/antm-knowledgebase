from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import click
import httpx
from qdrant_client.http import models as qm

from src.config import settings
from src.store import Store

_DOCTRINE_URLS = [
    "https://www.wellspringquestions.com/wellspring-belief-overview.html",
    "https://www.wellspringquestions.com/doctrinal-development.html",
]

_TAXONOMY_SYSTEM_SITE = (
    "You are analyzing pages from the ANTM (Association of New Testament Ministries) "
    "website that describe their doctrinal beliefs and theological development. "
    "Extract a canonical taxonomy of their core doctrines and theological topics.\n\n"
    "Return JSON with key \"doctrines\": a list of objects, each with:\n"
    "  slug: a short snake_case identifier (e.g. \"apostolic_authority\")\n"
    "  label: a human-readable label (e.g. \"Apostolic Authority\")\n"
    "  description: one sentence describing this doctrine as ANTM holds it\n\n"
    "Aim for 10-20 distinct doctrines. Cover all major topics found in the text. "
    "Use ONLY what the pages state — no outside theological assumptions."
)

_TAXONOMY_SYSTEM_NEWSLETTER = (
    "You are analyzing passages from ANTM (Association of New Testament Ministries) "
    "church newsletters — internal communications written by and for church members.\n\n"
    "Identify the theological and doctrinal topics these newsletters actually discuss. "
    "Focus on topics the writers themselves address (baptism, sanctification, leadership, "
    "kingdom of God, etc.), not external characterizations of the church.\n\n"
    "Return JSON with key \"doctrines\": a list of objects, each with:\n"
    "  slug: a short snake_case identifier (e.g. \"water_baptism\", \"apostolic_authority\")\n"
    "  label: a human-readable label (e.g. \"Water Baptism\")\n"
    "  description: one sentence on how this topic appears in ANTM newsletters\n\n"
    "Aim for 12-20 distinct topics grounded in what the passages actually say. "
    "Use ONLY topics evident in the provided passages."
)

_SEMANTIC_SYSTEM_TMPL = (
    "You analyze ONE OCR'd passage from an ANTM (Association of New Testament Ministries) "
    "newsletter or website and tag it with semantic metadata.\n\n"
    "DOCTRINE TAXONOMY — valid slugs:\n{taxonomy_lines}\n\n"
    "Return JSON with:\n"
    "  doctrines: list of slugs from the taxonomy above that this passage touches on "
    "(broad interpretation — include if the topic is clearly present, even indirectly; "
    "use [] only if genuinely no theological content)\n"
    "  other_doctrines: free-form doctrinal topics present but NOT in the taxonomy ([] if none)\n"
    "  themes: list of tags from: "
    "[expansion, decline, leadership_succession, controversy, discipline, anniversary, "
    "death_memorial, ordination, building_project, evangelism, missions, worship, "
    "baptism_testimony, healing, prophecy, church_planting, fellowship, administrative]\n"
    "  tone: ONE of: celebratory, solemn, instructional, administrative, narrative\n"
    "  sentiment: ONE of: positive, neutral, negative, mixed\n"
    "If the passage is a member-church directory listing or officer roster, "
    "return {{\"doctrines\": [], \"other_doctrines\": [], \"themes\": [\"administrative\"], "
    "\"tone\": \"administrative\", \"sentiment\": \"neutral\"}}."
)


def _build_semantic_system(taxonomy: list[dict]) -> str:
    lines = "\n".join(f"  {d['slug']}: {d['label']}" for d in taxonomy)
    return _SEMANTIC_SYSTEM_TMPL.format(taxonomy_lines=lines)


def _scroll_by_url(store: Store, url: str) -> list[str]:
    """Return all chunk_text values for the given URL."""
    texts = []
    offset = None
    url_filter = qm.Filter(
        must=[qm.FieldCondition(key="url", match=qm.MatchValue(value=url))]
    )
    while True:
        batch, offset = store.client.scroll(
            collection_name=store.collection,
            scroll_filter=url_filter,
            with_payload=["chunk_text", "chunk_index"],
            with_vectors=False,
            limit=100,
            offset=offset,
        )
        for p in sorted(batch, key=lambda x: (x.payload or {}).get("chunk_index", 0)):
            text = (p.payload or {}).get("chunk_text", "")
            if text:
                texts.append(text)
        if offset is None:
            break
    return texts


def _chat_json(text: str, system: str) -> dict:
    url = (settings.EXTRACT_URL or settings.OLLAMA_LM_URL).rstrip("/") + "/api/chat"
    payload = {
        "model": settings.EXTRACT_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
        "think": False,
    }
    resp = httpx.post(url, json=payload, timeout=45.0)
    resp.raise_for_status()
    content = resp.json().get("message", {}).get("content") or "{}"
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {}


def _sample_newsletter_chunks(store: Store, n: int = 80) -> list[str]:
    """Return up to n non-directory newsletter chunk texts for taxonomy sampling."""
    from src.extract import _is_directory_chunk
    candidates: list[str] = []
    offset = None
    nl_filter = qm.Filter(
        must=[qm.FieldCondition(key="source", match=qm.MatchValue(value="newsletter"))]
    )
    while True:
        batch, offset = store.client.scroll(
            collection_name=store.collection,
            scroll_filter=nl_filter,
            with_payload=["chunk_text"],
            with_vectors=False,
            limit=256,
            offset=offset,
        )
        for p in batch:
            text = (p.payload or {}).get("chunk_text", "")
            if len(text) > 120 and not _is_directory_chunk(text):
                candidates.append(text)
        if offset is None or len(candidates) >= n * 3:
            break
    # deterministic sample spread across candidates
    if len(candidates) <= n:
        return candidates
    step = len(candidates) // n
    return candidates[::step][:n]


def build_taxonomy(store: Store, source: str = "site") -> dict:
    """Build a doctrine taxonomy from Qdrant.

    source='site'       — use the curated belief/doctrinal-development pages
    source='newsletter' — sample narrative newsletter chunks
    """
    if source == "newsletter":
        click.echo("sampling newsletter chunks for taxonomy...", err=True)
        all_chunks = _sample_newsletter_chunks(store)
        click.echo(f"  sampled {len(all_chunks)} newsletter chunks", err=True)
        if not all_chunks:
            raise click.ClickException("No newsletter chunks found in Qdrant.")
        system = _TAXONOMY_SYSTEM_NEWSLETTER
        source_label = "newsletter_chunks"
    else:
        all_chunks = []
        for url in _DOCTRINE_URLS:
            chunks = _scroll_by_url(store, url)
            all_chunks.extend(chunks)
            click.echo(f"  {url}: {len(chunks)} chunks", err=True)
        if not all_chunks:
            raise click.ClickException(
                "No doctrine page chunks found in Qdrant. "
                "Run ingest first (src/ingest.py) to load the site."
            )
        system = _TAXONOMY_SYSTEM_SITE
        source_label = "site_doctrine_pages"

    combined = "\n\n---\n\n".join(all_chunks)
    click.echo(f"calling LLM on {len(combined)} chars...", err=True)
    result = _chat_json(combined[:14000], system)
    doctrines = result.get("doctrines", [])
    if not doctrines:
        raise click.ClickException("LLM returned empty doctrine list — check model output")
    return {"doctrines": doctrines, "source": source_label}


def _iter_all_chunks(store: Store):
    """Yield (chunk_text, url, chunk_index) for every point in the collection."""
    offset = None
    while True:
        batch, offset = store.client.scroll(
            collection_name=store.collection,
            with_payload=["chunk_text", "url", "chunk_index"],
            with_vectors=False,
            limit=256,
            offset=offset,
        )
        for p in batch:
            payload = p.payload or {}
            yield (
                payload.get("chunk_text", ""),
                payload.get("url", ""),
                payload.get("chunk_index", 0),
            )
        if offset is None:
            break


def tag_chunk(text: str, url: str, chunk_index: int,
              taxonomy: list[dict]) -> dict:
    """Run semantic tagging on one chunk. Returns a dict ready for semantic_chunks.json."""
    system = _build_semantic_system(taxonomy)
    raw = _chat_json(text, system)
    known_slugs = {d["slug"] for d in taxonomy}
    doctrines = [d for d in raw.get("doctrines", []) if d in known_slugs]
    return {
        "url": url,
        "chunk_index": chunk_index,
        "doctrines": doctrines,
        "other_doctrines": raw.get("other_doctrines", []),
        "themes": raw.get("themes", []),
        "tone": raw.get("tone", ""),
        "sentiment": raw.get("sentiment", ""),
    }


@click.group()
def cli() -> None:
    """Semantic extraction commands."""


@cli.command("build-taxonomy")
@click.option("--out", default="data/facts/doctrine_taxonomy.json", show_default=True,
              help="Output taxonomy JSON path")
@click.option("--collection", default=None, help="Override QDRANT_COLLECTION")
@click.option("--source", default="newsletter",
              type=click.Choice(["site", "newsletter"]), show_default=True,
              help="Source for taxonomy: site=doctrine pages, newsletter=sampled chunks")
def build_taxonomy_cmd(out: str, collection: str | None, source: str) -> None:
    """Build the doctrine taxonomy JSON from Qdrant content."""
    store = Store(collection=collection)
    taxonomy = build_taxonomy(store, source=source)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(taxonomy, indent=2, ensure_ascii=False), encoding="utf-8")
    click.echo(f"wrote {len(taxonomy['doctrines'])} doctrine tags -> {out}", err=True)
    for d in taxonomy["doctrines"]:
        click.echo(f"  {d['slug']}: {d['label']}")


@cli.command("tag-chunks")
@click.option("--taxonomy", default="data/facts/doctrine_taxonomy.json", show_default=True,
              help="Doctrine taxonomy JSON (from build-taxonomy)")
@click.option("--out", default="data/facts/semantic_chunks.json", show_default=True,
              help="Output semantic chunk tags JSON")
@click.option("--collection", default=None, help="Override QDRANT_COLLECTION")
@click.option("--limit", type=int, default=None, help="Process only first N chunks (debug)")
def tag_chunks_cmd(taxonomy: str, out: str, collection: str | None, limit: int | None) -> None:
    """Tag every chunk in Qdrant with doctrine/theme/tone metadata."""
    tax_data = json.loads(Path(taxonomy).read_text(encoding="utf-8"))
    taxonomy_list = tax_data.get("doctrines", [])
    click.echo(f"taxonomy: {len(taxonomy_list)} slugs", err=True)

    store = Store(collection=collection)
    chunks = [
        (text, url, idx)
        for text, url, idx in _iter_all_chunks(store)
        if text.strip()
    ]
    if limit is not None:
        chunks = chunks[:limit]
    click.echo(
        f"tagging {len(chunks)} chunks with {settings.EXTRACT_MODEL} "
        f"(concurrency {settings.EXTRACT_CONCURRENCY})...",
        err=True,
    )

    def work(item):
        text, url, idx = item
        try:
            return tag_chunk(text, url, idx, taxonomy_list)
        except Exception as e:
            click.echo(f"  chunk {url}#{idx} failed: {e}", err=True)
            return {"url": url, "chunk_index": idx,
                    "doctrines": [], "other_doctrines": [],
                    "themes": [], "tone": "", "sentiment": ""}

    with ThreadPoolExecutor(max_workers=settings.EXTRACT_CONCURRENCY) as pool:
        results = list(pool.map(work, chunks))

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    click.echo(f"wrote {len(results)} chunk tags -> {out}", err=True)


if __name__ == "__main__":
    cli()
