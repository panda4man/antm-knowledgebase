from __future__ import annotations

import json
import re
import sys

import click
import httpx

from src.config import settings
from src.embed import EmbedClient
from src.store import SearchHit, Store


SYSTEM_PROMPT = (
    "You answer questions about Wellspring Church using ONLY the provided context.\n"
    "Each context block is numbered like [1], [2], etc.\n"
    "When you make a claim, cite the supporting block(s) inline using the same "
    "bracketed numbers, e.g. \"...Norman started in Cadiz, OH in 1966 [1][3].\"\n"
    "If the context does not contain the answer, reply exactly: "
    '"Not found in source material."\n'
    "Quote or paraphrase faithfully. Do not infer beyond the text. "
    "Do not use outside knowledge.\n"
    "Do NOT include a Sources or References section yourself — the caller will "
    "append one."
)


CITE_RE = re.compile(r"\[(\d+)\]")


def _build_user_prompt(question: str, hits: list[SearchHit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        title = h.title or h.url
        blocks.append(f"[{i}] {title} — {h.url}\n{h.chunk_text}")
    context = "\n\n".join(blocks)
    return f"Question: {question}\n\nContext:\n\n{context}"


def _stream_chat(question: str, hits: list[SearchHit]) -> str:
    url = settings.OLLAMA_LM_URL.rstrip("/") + "/api/chat"
    payload = {
        "model": settings.LM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(question, hits)},
        ],
        "stream": True,
        "options": {"temperature": 0.1},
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


def generate_answer(question: str, hits: list[SearchHit]) -> str:
    """Non-streaming counterpart to _stream_chat for non-terminal callers (e.g. web).

    Reuses the same prompt and model; returns the full answer string without
    writing to stdout.
    """
    url = settings.OLLAMA_LM_URL.rstrip("/") + "/api/chat"
    payload = {
        "model": settings.LM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(question, hits)},
        ],
        "stream": False,
        "options": {"temperature": 0.1},
    }
    resp = httpx.post(url, json=payload, timeout=None)
    resp.raise_for_status()
    data = resp.json()
    return data.get("message", {}).get("content", "")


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
    store = Store()

    with EmbedClient() as embedder:
        qvec = embedder.embed(q)

    hits = store.search(qvec, q, top_k=k, source=source)
    if not hits:
        click.echo("Not found in source material.")
        click.echo("\nReferences:\n  (none)")
        return

    if show_context:
        click.echo("=== retrieved context ===", err=True)
        for i, h in enumerate(hits, 1):
            click.echo(f"[{i}] score={h.score:.3f} {h.url}", err=True)
        click.echo("=== answer ===", err=True)

    answer = _stream_chat(q, hits)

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
