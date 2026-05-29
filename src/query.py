from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import click
import httpx

from src.config import settings
from src.embed import EmbedClient
from src.store import SearchHit, Store


def retrieve(
    store: Store,
    embedder: EmbedClient,
    question: str,
    top_k: int,
    source: str | None = None,
) -> list[SearchHit]:
    """Embed, hybrid-search, and (when RERANK_ENABLED) LLM-rerank down to top_k.

    With reranking off this is plain hybrid retrieval. With it on, a wider
    candidate pool (RERANK_CANDIDATES) is fetched, listwise-reranked, then
    trimmed back to top_k. Shared by the CLI and web entry points.
    """
    qvec = embedder.embed(question)
    if not settings.RERANK_ENABLED:
        return store.search(qvec, question, top_k=top_k, source=source)

    from src.rerank import RerankClient

    pool = max(settings.RERANK_CANDIDATES, top_k)
    hits = store.search(qvec, question, top_k=pool, source=source)
    with RerankClient() as reranker:
        hits = reranker.rerank(question, hits)
    return hits[:top_k]


CITE_RE = re.compile(r"\[(\d+)\]")

NOT_FOUND = "Not found in source material."

# Synthesis is map -> reduce. Each passage is inspected in ISOLATION (the map step),
# then the surviving evidence is combined (the reduce step). This is deliberate: a
# small model reliably extracts a fact from a single passage, but loses a fact buried
# below noisy OCR distractors in a multi-block prompt (primacy / lost-in-the-middle).
# Per-chunk extraction is position-independent, so the answer no longer depends on the
# reranker floating the right chunk to the top.

_MAP_SYSTEM = (
    "You are checking ONE source passage. It is OCR'd and may be garbled, and may "
    "include directory or member-list entries. If the passage contains information "
    "that helps answer the question, output that information concisely (you may quote "
    "the relevant fragment); treat directory/list entries as facts. If it does not "
    "help answer the question, output exactly: NONE. Use ONLY the passage — no "
    "outside knowledge."
)

_REDUCE_SYSTEM = (
    "You answer questions about Wellspring Church using ONLY the evidence blocks "
    "provided. Each block is numbered like [1], [2] and was extracted from a source "
    "passage. When you make a claim, cite the supporting block(s) inline using the "
    "same bracketed numbers, e.g. \"...started in Cadiz, OH in 1966 [1][3].\" If the "
    f'evidence does not answer the question, reply exactly: "{NOT_FOUND}" Do not use '
    "outside knowledge. Do NOT include a Sources or References section yourself — "
    "the caller will append one."
)


def _chat_once(messages: list[dict]) -> str:
    """Single non-streaming chat completion against the Ollama LM."""
    url = settings.OLLAMA_LM_URL.rstrip("/") + "/api/chat"
    payload = {
        "model": settings.LM_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0},
    }
    resp = httpx.post(url, json=payload, timeout=None)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


def _chat_stream(messages: list[dict]) -> str:
    """Streaming chat completion: writes to stdout and returns the full text."""
    url = settings.OLLAMA_LM_URL.rstrip("/") + "/api/chat"
    payload = {
        "model": settings.LM_MODEL,
        "messages": messages,
        "stream": True,
        "options": {"temperature": 0},
    }
    answer_parts: list[str] = []
    with httpx.stream("POST", url, json=payload, timeout=None) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            piece = event.get("message", {}).get("content", "")
            if piece:
                answer_parts.append(piece)
                sys.stdout.write(piece)
                sys.stdout.flush()
            if event.get("done"):
                break
    sys.stdout.write("\n")
    sys.stdout.flush()
    return "".join(answer_parts)


def _parse_extraction(text: str) -> str | None:
    """Map-step output -> the extracted fact, or None when the passage is irrelevant."""
    text = text.strip()
    if not text or text.strip(".").upper() == "NONE":
        return None
    return text


def _map_extract(question: str, hits: list[SearchHit]) -> list[tuple[int, str]]:
    """Inspect each passage in isolation; keep (1-based index, extracted fact) pairs.

    Runs the per-chunk calls in parallel; ThreadPoolExecutor.map preserves order, so
    the returned evidence keeps original hit order (and thus citation indices)."""
    items = list(enumerate(hits, 1))

    def work(item: tuple[int, SearchHit]) -> tuple[int, str] | None:
        idx, h = item
        messages = [
            {"role": "system", "content": _MAP_SYSTEM},
            {"role": "user", "content": f"Question: {question}\n\nPassage [{idx}]:\n{h.chunk_text}"},
        ]
        info = _parse_extraction(_chat_once(messages))
        return (idx, info) if info else None

    if not items:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(items))) as pool:
        results = list(pool.map(work, items))
    return [r for r in results if r is not None]


def _reduce_messages(question: str, extractions: list[tuple[int, str]]) -> list[dict]:
    evidence = "\n\n".join(f"[{i}] {info}" for i, info in extractions)
    return [
        {"role": "system", "content": _REDUCE_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nEvidence:\n\n{evidence}"},
    ]


def generate_answer(question: str, hits: list[SearchHit]) -> str:
    """Map-reduce synthesis for non-terminal callers (e.g. web). No stdout."""
    extractions = _map_extract(question, hits)
    if not extractions:
        return NOT_FOUND
    return _chat_once(_reduce_messages(question, extractions))


def _stream_answer(question: str, hits: list[SearchHit]) -> str:
    """Map-reduce synthesis for the CLI: streams the reduce step to stdout."""
    extractions = _map_extract(question, hits)
    if not extractions:
        sys.stdout.write(NOT_FOUND + "\n")
        sys.stdout.flush()
        return NOT_FOUND
    return _chat_stream(_reduce_messages(question, extractions))


def _osc8(url: str, text: str) -> str:
    """Wrap text in an OSC 8 terminal hyperlink (iTerm2, wezterm, modern terminals)."""
    return f"\033]8;;{url}\033\\{text}\033]8;;\033\\"


def _shorten(text: str, max_chars: int) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0]
    return cut + " …"


def _cited_indices(answer: str, total: int) -> list[int]:
    cited: list[int] = []
    seen: set[int] = set()
    for m in CITE_RE.finditer(answer):
        idx = int(m.group(1))
        if 1 <= idx <= total and idx not in seen:
            seen.add(idx)
            cited.append(idx)
    return cited


@click.command()
@click.argument("question", nargs=-1, required=True)
@click.option("--top-k", type=int, default=None, help="Override TOP_K from settings")
@click.option(
    "--snippet-chars",
    type=int,
    default=400,
    help="Max characters per snippet in references section",
)
@click.option(
    "--all-sources",
    is_flag=True,
    help="Show every retrieved chunk, not just the ones the model cited",
)
@click.option(
    "--no-hyperlinks",
    is_flag=True,
    help="Disable OSC 8 terminal hyperlinks (use plain URLs)",
)
@click.option("--show-context", is_flag=True, help="Print retrieved chunks before the answer")
@click.option(
    "--source",
    type=click.Choice(["site", "newsletter"]),
    default=None,
    help="Restrict retrieval to one source (default: search all)",
)
def main(
    question: tuple[str, ...],
    top_k: int | None,
    snippet_chars: int,
    all_sources: bool,
    no_hyperlinks: bool,
    show_context: bool,
    source: str | None,
) -> None:
    """Ask a natural-language question against the wellspring knowledge base."""
    q = " ".join(question).strip()
    if not q:
        click.echo("empty question", err=True)
        sys.exit(1)

    k = top_k or settings.TOP_K

    from pathlib import Path as _Path

    from src import facts as facts_mod

    if (settings.ROUTER_ENABLED and _Path(settings.FACTS_DB).exists()
            and facts_mod.route(q) == "structured"):
        conn = facts_mod.connect(settings.FACTS_DB)
        click.echo(facts_mod.answer_structured(q, conn))
        return

    store = Store()

    with EmbedClient() as embedder:
        hits = retrieve(store, embedder, q, top_k=k, source=source)
    if not hits:
        click.echo("Not found in source material.")
        click.echo("\nReferences:\n  (none)")
        return

    if show_context:
        click.echo("=== retrieved context ===", err=True)
        for i, h in enumerate(hits, 1):
            click.echo(f"[{i}] score={h.score:.3f} {h.url}", err=True)
        click.echo("=== answer ===", err=True)

    answer = _stream_answer(q, hits)

    cited = _cited_indices(answer, len(hits))
    indices = (
        list(range(1, len(hits) + 1))
        if all_sources or not cited
        else cited
    )

    use_links = sys.stdout.isatty() and not no_hyperlinks

    click.echo("\nReferences:")
    for n in indices:
        h = hits[n - 1]
        title = h.title or h.url
        url_display = _osc8(h.url, h.url) if use_links else h.url
        title_display = _osc8(h.url, title) if use_links else title
        click.echo(f"\n  [{n}] {title_display}")
        click.echo(f"      {url_display}")
        click.echo(f"      score={h.score:.3f}")
        snippet = _shorten(h.chunk_text, snippet_chars)
        for line in snippet.splitlines() or [snippet]:
            click.echo(f"      “{line}”")


if __name__ == "__main__":
    main()
