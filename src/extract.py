from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import click
import httpx

from src.config import settings
from src.store import Store

_EXTRACT_SYSTEM = (
    "This is an ANTM (Association of New Testament Ministries) newsletter footer "
    "containing a member-church directory and an officer roster. Return JSON with "
    "keys \"churches\" and \"people\".\n"
    "churches: every church in the 'Current Member Churches Include' list, with name "
    "(as written), city, region (state or province), country. Use null for any field "
    "not present. Do NOT repeat the country as the region.\n"
    "people: every person in the 'ANTM Ministries' officer roster, with name and "
    "roles = a list of {title} where title is their stated office (e.g. Senior "
    "Apostle, Apostle, Executive Secretary, Treasurer, Prophet, Bishop, Elder). These "
    "are organization-level roles — do NOT attach a church to them.\n"
    "Use ONLY the passage. If it is not a directory footer, return "
    "{\"churches\": [], \"people\": []}."
)


def _is_directory_chunk(text: str) -> bool:
    """True for the member-church directory footer (which also holds the officer roster)."""
    return "current member churches" in text.lower()

_PLACEHOLDERS: frozenset[str] = frozenset({
    "not specified", "unknown", "n/a", "none", "not stated",
})

_JUNK_NAMES: frozenset[str] = frozenset({
    "antm churches", "antm", "not specified", "the church", "church", "antm ministries",
})


def _clean(value: str | None) -> str | None:
    """Return None if value is empty, whitespace, or a known placeholder string."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if stripped.lower() in _PLACEHOLDERS:
        return None
    return stripped


def _extract_chunk(text: str, url: str, chat_json) -> dict:
    """Extract church/person facts from one chunk; tag each record with provenance."""
    raw = chat_json(text)
    prov = {"url": url, "excerpt": text[:160]}
    for c in raw.get("churches", []):
        c["_prov"] = prov
    for p in raw.get("people", []):
        p["_prov"] = prov
    return {"churches": raw.get("churches", []), "people": raw.get("people", [])}


def _chat_json(text: str, system: str = _EXTRACT_SYSTEM) -> dict:
    """One structured-output extraction call against the configured extract model."""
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
    resp = httpx.post(url, json=payload, timeout=None)
    resp.raise_for_status()
    content = resp.json().get("message", {}).get("content") or "{}"
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"churches": [], "people": []}


def _coerce_roles(roles: list) -> list[dict]:
    """Roles may arrive as bare strings (e.g. 'Senior Apostle') or dicts; normalize to dicts."""
    out = []
    for r in roles or []:
        if isinstance(r, str):
            out.append({"title": r})
        elif isinstance(r, dict) and r.get("title"):
            out.append(r)
    return out


_RESOLVE_SYSTEM = (
    "You consolidate a noisy, OCR-derived list of ANTM member churches and officers "
    "into a clean canonical list. Input is JSON with \"churches\" and \"people\". "
    "MERGE duplicate or variant spellings of the same church into ONE record (choose "
    "the clearest full name); fix obvious OCR errors in names; set city/region/country "
    "correctly and do NOT duplicate the country as the region; correct a country that "
    "is clearly wrong (e.g. a Brazilian or Indian city tagged USA); DROP fragments that "
    "are not real churches. For people, merge duplicates and make roles a list of "
    "{title}. Do NOT invent any church or person not present in the input. Return JSON "
    "with the same shape: {\"churches\":[{name,city,region,country,status}], "
    "\"people\":[{name,roles:[{title}]}]}."
)


def _resolve_canonical(facts: dict, chat_json) -> dict:
    """Send the normalized facts through an LLM consolidation pass to clean up OCR noise."""
    payload = json.dumps({"churches": facts.get("churches", []),
                          "people": facts.get("people", [])}, ensure_ascii=False)
    raw = chat_json(payload, system=_RESOLVE_SYSTEM)
    return {"churches": raw.get("churches", []), "people": raw.get("people", [])}


def _norm_key(name: str) -> str:
    return " ".join(name.split()).strip().lower()


def _normalize(candidates: list[dict]) -> dict:
    """Merge per-chunk extraction candidates into deduped canonical records."""
    churches: dict[str, dict] = {}
    people: dict[str, dict] = {}

    for cand in candidates:
        for c in cand.get("churches", []):
            key = _norm_key(c.get("name", ""))
            if not key or key in _JUNK_NAMES:
                continue
            rec = churches.setdefault(key, {
                "name": c["name"], "city": None, "region": None,
                "country": None, "status": None, "provenance": []})
            for f in ("city", "region", "country", "status"):
                if not rec[f]:
                    rec[f] = _clean(c.get(f))
            if c.get("_prov"):
                rec["provenance"].append(c["_prov"])
        for p in cand.get("people", []):
            key = _norm_key(p.get("name", ""))
            if not key:
                continue
            rec = people.setdefault(key, {"name": p["name"], "roles": [], "provenance": []})
            for r in _coerce_roles(p.get("roles")):
                if r not in rec["roles"]:
                    rec["roles"].append(r)
            if p.get("_prov"):
                rec["provenance"].append(p["_prov"])

    return {"churches": list(churches.values()), "people": list(people.values())}


def _iter_chunks(collection: str | None):
    store = Store(collection=collection)
    offset = None
    while True:
        batch, offset = store.client.scroll(
            collection_name=store.collection,
            with_payload=["chunk_text", "url"], with_vectors=False,
            limit=256, offset=offset)
        for p in batch:
            payload = p.payload or {}
            yield payload.get("chunk_text", ""), payload.get("url", "")
        if offset is None:
            break


@click.command()
@click.option("--out", default="data/facts/facts.json", help="Output facts JSON path")
@click.option("--collection", default=None, help="Override QDRANT_COLLECTION")
@click.option("--limit", type=int, default=None, help="Process only the first N chunks")
@click.option("--all-chunks/--directory-only", default=False,
              help="Process all chunks (default: only member-church directory footers)")
@click.option("--resolve/--no-resolve", default=True,
              help="Run LLM consolidation pass to merge OCR duplicates (default: on)")
def main(out: str, collection: str | None, limit: int | None, all_chunks: bool,
         resolve: bool) -> None:
    """Extract structured church/person facts from the corpus into a reviewable JSON."""
    chunks = list(_iter_chunks(collection))
    if not all_chunks:
        chunks = [(t, u) for (t, u) in chunks if _is_directory_chunk(t)]
        click.echo(f"{len(chunks)} directory chunks matched.", err=True)
    if limit is not None:
        chunks = chunks[:limit]
    click.echo(f"extracting from {len(chunks)} chunks with {settings.EXTRACT_MODEL} "
               f"(concurrency {settings.EXTRACT_CONCURRENCY})...", err=True)

    def work(item):
        text, url = item
        if not text.strip():
            return {"churches": [], "people": []}
        try:
            return _extract_chunk(text, url, _chat_json)
        except Exception as e:
            click.echo(f"  chunk {url} failed: {e}", err=True)
            return {"churches": [], "people": []}

    with ThreadPoolExecutor(max_workers=settings.EXTRACT_CONCURRENCY) as pool:
        candidates = list(pool.map(work, chunks))

    facts = _normalize(candidates)

    if resolve:
        try:
            facts = _resolve_canonical(facts, _chat_json)
            click.echo("LLM consolidation pass complete.", err=True)
        except Exception as e:
            click.echo(f"LLM consolidation pass failed (keeping unresolved facts): {e}",
                       err=True)

    resolution_note = "with LLM consolidation" if resolve else "without LLM consolidation"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    click.echo(f"wrote {len(facts['churches'])} churches, {len(facts['people'])} people "
               f"({resolution_note}) -> {out}", err=True)


if __name__ == "__main__":
    main()
