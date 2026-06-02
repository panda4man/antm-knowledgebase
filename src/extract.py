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

_NARRATIVE_EXTRACT_SYSTEM = (
    "You extract family and event facts from ONE OCR'd ANTM newsletter passage. "
    "Return JSON with keys \"churches\" and \"people\".\n"
    "churches: any church mentioned with an open or close date. Include name, "
    "opened (year/date if stated), closed (year/date if stated, else null).\n"
    "people: any person mentioned with family relations, roles, or membership events. "
    "For each person: name, "
    "roles (list of {title, church} where title is their stated role at that church, "
    "e.g. 'pastor', 'elder', 'bishop', 'apostle', and church is the church name "
    "they serve at or null; leave empty list if no role stated), "
    "family (list of {relation, person} "
    "where relation is 'parent', 'child', 'spouse', or 'sibling'), "
    "events (list of {type, church, date, note} where type is one of 'joined', 'left', "
    "'founded', 'closed', 'baptized', 'ordained', 'died'; "
    "date is the year/date mentioned or null; note is a "
    "brief phrase from the text explaining the event, or null).\n"
    "Use ONLY what the passage states. If nothing relevant, return "
    "{\"churches\": [], \"people\": []}."
)


def _is_directory_chunk(text: str) -> bool:
    """True for the member-church directory footer (which also holds the officer roster)."""
    return "current member churches" in text.lower()


_NARRATIVE_KEYWORDS = frozenset({
    "son", "daughter", "child", "children", "grandchild", "grandchildren",
    "wife", "husband", "married", "spouse", "sibling", "brother", "sister",
    "father", "mother", "parent", "family",
    "joined", "left", "departed", "founded", "opened", "closed", "planted",
    "passed away", "died", "moved", "transferred",
    "baptized", "baptised", "baptism", "ordained", "ordination",
})

def _is_narrative_chunk(text: str) -> bool:
    """True for narrative passages likely to contain family or event facts."""
    low = text.lower()
    if _is_directory_chunk(low):   # directory footers are handled by the other pass
        return False
    return any(kw in low for kw in _NARRATIVE_KEYWORDS)


_ORG_EXTRACT_SYSTEM = (
    "You extract organization-level events from ONE OCR'd ANTM (Association of New "
    "Testament Ministries) newsletter passage. Return JSON with key \"org_events\".\n"
    "Each event: event_type (one of: leadership_transition, church_merger, church_rename, "
    "expulsion, governance_change, power_consolidation, association_founding, "
    "disciplinary_action), "
    "date (year or YYYY-MM-DD if stated, else null), "
    "date_approx (human-readable qualifier if the date is uncertain, else null), "
    "actor (the primary person driving the event, or null), "
    "subject (the affected person or church name, or null), "
    "church (church name most affected, or null), "
    "description (one sentence describing what happened), "
    "excerpt (verbatim phrase from the passage that supports this event, max 120 chars).\n"
    "Only extract events affecting the ENTIRE association or its governance — NOT "
    "individual membership events like someone joining a single congregation. "
    "If no org-level events are present, return {\"org_events\": []}.\n"
    "Use ONLY the passage. Do not invent."
)

_ORG_KEYWORDS = frozenset({
    "association", "antm", "board", "treasurer", "secretary", "governance",
    "senior apostle", "executive", "incorporated", "501(c)", "tax-exempt",
    "merge", "merger", "dissolv", "transition", "leadership",
    "ouster", "removed", "expelled", "dismissed", "resigned",
    "took over", "took control", "consolidated", "new direction",
    "pastor otis", "christopher otis", "chris otis",
})


def _is_org_chunk(text: str) -> bool:
    """True for passages likely to contain association-level governance events."""
    low = text.lower()
    if _is_directory_chunk(low):
        return False
    return any(kw in low for kw in _ORG_KEYWORDS)


def _normalize_org_events(candidates: list[dict]) -> list[dict]:
    """Dedupe org events on (event_type, date, actor, subject)."""
    seen: set[tuple] = set()
    out: list[dict] = []
    for cand in candidates:
        for ev in cand.get("org_events", []):
            key = (
                ev.get("event_type", ""),
                ev.get("date") or "",
                ev.get("actor") or "",
                ev.get("subject") or "",
            )
            if key not in seen:
                seen.add(key)
                out.append(ev)
    return out

_PLACEHOLDERS: frozenset[str] = frozenset({
    "not specified", "unknown", "n/a", "none", "not stated",
})

_JUNK_NAMES: frozenset[str] = frozenset({
    "antm churches", "antm", "not specified", "the church", "church", "antm ministries",
})


def _clean(value) -> str | None:
    """Return None if value is empty, whitespace, or a known placeholder string."""
    if value is None:
        return None
    stripped = str(value).strip()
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
    resp = httpx.post(url, json=payload, timeout=120.0)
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


def _attach_provenance(canonical: list[dict], candidates: list[dict]) -> list[dict]:
    """Best-effort: union provenance from candidate records whose normalized name
    overlaps the canonical name (substring either direction)."""
    index: dict[str, list] = {}
    for c in candidates:
        index.setdefault(_norm_key(c.get("name", "")), []).extend(c.get("provenance", []))
    for item in canonical:
        k = _norm_key(item.get("name", ""))
        prov: list = []
        for ck, plist in index.items():
            if ck and k and (ck in k or k in ck):
                prov.extend(plist)
        item["provenance"] = prov
    return canonical


def _resolve_canonical(facts: dict, chat_json) -> dict:
    """Send the normalized facts through an LLM consolidation pass to clean up OCR noise.

    Sends a compact payload (no provenance/excerpts) to avoid overflowing small models,
    then re-attaches provenance from the original candidates after resolution.
    Falls back to the original facts if the model returns an empty result.
    """
    in_churches = facts.get("churches", [])
    in_people = facts.get("people", [])
    slim_churches = [
        {k: c[k] for k in ("name", "city", "region", "country", "status") if c.get(k) is not None}
        for c in in_churches
    ]
    slim_people = [{"name": p.get("name"), "roles": p.get("roles", [])} for p in in_people]
    payload = json.dumps({"churches": slim_churches, "people": slim_people}, ensure_ascii=False)
    raw = chat_json(payload, system=_RESOLVE_SYSTEM)
    out_c = raw.get("churches", [])
    out_p = raw.get("people", [])
    if not out_c and not out_p and (in_churches or in_people):
        return facts  # consolidation failed/empty; keep candidates rather than wipe
    return {
        "churches": _attach_provenance(out_c, in_churches),
        "people": _attach_provenance(out_p, in_people),
    }


def _norm_key(name: str) -> str:
    return " ".join(name.split()).strip().lower()


def _dedupe_churches(churches: list[dict]) -> list[dict]:
    merged: dict[str, dict] = {}
    for c in churches:
        key = _norm_key(c.get("name", ""))
        if not key:
            continue
        # null a region that merely repeats the country
        region, country = c.get("region"), c.get("country")
        if region and country and region.strip().lower() == country.strip().lower():
            c = {**c, "region": None}
        if key not in merged:
            merged[key] = {**c, "provenance": list(c.get("provenance", []))}
        else:
            rec = merged[key]
            for f in ("city", "region", "country", "status", "opened", "closed"):
                if not rec.get(f) and c.get(f):
                    rec[f] = c[f]
            rec["provenance"].extend(c.get("provenance", []))
    return list(merged.values())


def _dedupe_people(people: list[dict]) -> list[dict]:
    merged: dict[str, dict] = {}
    for p in people:
        key = _norm_key(p.get("name", ""))
        if not key:
            continue
        titles = [r for r in _coerce_roles(p.get("roles"))
                  if r.get("title", "").strip()]
        if key not in merged:
            merged[key] = {"name": p["name"], "roles": [], "family": [], "events": [], "provenance": list(p.get("provenance", []))}
        rec = merged[key]
        seen = {r["title"] for r in rec["roles"]}
        for r in titles:
            if r["title"] not in seen:
                rec["roles"].append(r)
                seen.add(r["title"])
        for rel in p.get("family", []):
            if rel and rel not in rec["family"]:
                rec["family"].append(rel)
        for ev in p.get("events", []):
            if ev and ev not in rec["events"]:
                rec["events"].append(ev)
        rec["provenance"].extend(p.get("provenance", []))
    return list(merged.values())


def _postclean(facts: dict) -> dict:
    """Deterministic cleanup: null region==country, dedupe by normalized name, drop empty roles."""
    return {
        "churches": _dedupe_churches(facts.get("churches", [])),
        "people": _dedupe_people(facts.get("people", [])),
    }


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
                "country": None, "status": None,
                "opened": None, "closed": None, "provenance": []})
            for f in ("city", "region", "country", "status", "opened", "closed"):
                if not rec[f]:
                    rec[f] = _clean(c.get(f))
            if c.get("_prov"):
                rec["provenance"].append(c["_prov"])
        for p in cand.get("people", []):
            key = _norm_key(p.get("name", ""))
            if not key:
                continue
            rec = people.setdefault(key, {
                "name": p["name"], "roles": [], "family": [], "events": [], "provenance": []})
            for r in _coerce_roles(p.get("roles")):
                if r not in rec["roles"]:
                    rec["roles"].append(r)
            for rel in p.get("family", []):
                if rel and rel not in rec["family"]:
                    rec["family"].append(rel)
            for ev in p.get("events", []):
                if ev and ev not in rec["events"]:
                    rec["events"].append(ev)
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
@click.option("--narrative-only", is_flag=True, default=False,
              help="Process only narrative chunks (family/event keywords); uses narrative prompt")
@click.option("--org-only", is_flag=True, default=False,
              help="Process only org-governance chunks; outputs {org_events:[...]} JSON")
@click.option("--resolve/--no-resolve", default=True,
              help="Run LLM consolidation pass to merge OCR duplicates (default: on)")
def main(out: str, collection: str | None, limit: int | None, all_chunks: bool,
         narrative_only: bool, org_only: bool, resolve: bool) -> None:
    """Extract structured church/person facts from the corpus into a reviewable JSON."""
    if narrative_only and org_only:
        raise click.UsageError("--narrative-only and --org-only are mutually exclusive")
    if all_chunks and org_only:
        raise click.UsageError("--all-chunks and --org-only are mutually exclusive")

    chunks = list(_iter_chunks(collection))
    if narrative_only:
        chunks = [(t, u) for (t, u) in chunks if _is_narrative_chunk(t)]
        click.echo(f"{len(chunks)} narrative chunks matched.", err=True)
    elif org_only:
        chunks = [(t, u) for (t, u) in chunks if _is_org_chunk(t)]
        click.echo(f"{len(chunks)} org-governance chunks matched.", err=True)
    elif not all_chunks:
        chunks = [(t, u) for (t, u) in chunks if _is_directory_chunk(t)]
        click.echo(f"{len(chunks)} directory chunks matched.", err=True)
    if limit is not None:
        chunks = chunks[:limit]
    click.echo(f"extracting from {len(chunks)} chunks with {settings.EXTRACT_MODEL} "
               f"(concurrency {settings.EXTRACT_CONCURRENCY})...", err=True)

    if org_only:
        def work_org(item):
            text, url = item
            if not text.strip():
                return {"org_events": []}
            try:
                raw = _chat_json(text, system=_ORG_EXTRACT_SYSTEM)
                return {"org_events": raw.get("org_events", [])}
            except Exception as e:
                click.echo(f"  chunk {url} failed: {e}", err=True)
                return {"org_events": []}

        with ThreadPoolExecutor(max_workers=settings.EXTRACT_CONCURRENCY) as pool:
            candidates = list(pool.map(work_org, chunks))

        out_path = out if out != "data/facts/facts.json" else "data/facts/org_events.json"
        events = _normalize_org_events(candidates)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(
            json.dumps({"org_events": events}, indent=2, ensure_ascii=False), encoding="utf-8")
        click.echo(f"wrote {len(events)} org events -> {out_path}", err=True)
        return

    extract_system = _NARRATIVE_EXTRACT_SYSTEM if narrative_only else _EXTRACT_SYSTEM

    def work(item):
        text, url = item
        if not text.strip():
            return {"churches": [], "people": []}
        try:
            return _extract_chunk(text, url,
                                  lambda t: _chat_json(t, system=extract_system))
        except Exception as e:
            click.echo(f"  chunk {url} failed: {e}", err=True)
            return {"churches": [], "people": []}

    with ThreadPoolExecutor(max_workers=settings.EXTRACT_CONCURRENCY) as pool:
        candidates = list(pool.map(work, chunks))

    facts = _normalize(candidates)
    if resolve and not narrative_only:   # resolve only meaningful on directory pass
        try:
            facts = _resolve_canonical(facts, _chat_json)
            click.echo("LLM consolidation pass complete.", err=True)
        except Exception as e:
            click.echo(f"consolidation failed, keeping raw: {e}", err=True)
    facts = _postclean(facts)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    click.echo(
        f"wrote {len(facts['churches'])} churches, {len(facts['people'])} people"
        f"{' (with LLM consolidation)' if resolve and not narrative_only else ''} -> {out}",
        err=True)


if __name__ == "__main__":
    main()
