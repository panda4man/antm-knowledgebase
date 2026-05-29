from __future__ import annotations


def _norm_key(name: str) -> str:
    return " ".join(name.split()).strip().lower()


def _normalize(candidates: list[dict]) -> dict:
    """Merge per-chunk extraction candidates into deduped canonical records."""
    churches: dict[str, dict] = {}
    people: dict[str, dict] = {}

    for cand in candidates:
        for c in cand.get("churches", []):
            key = _norm_key(c.get("name", ""))
            if not key:
                continue
            rec = churches.setdefault(key, {
                "name": c["name"], "city": None, "region": None,
                "country": None, "status": None, "provenance": []})
            for f in ("city", "region", "country", "status"):
                if not rec[f] and c.get(f):
                    rec[f] = c[f]
            if c.get("_prov"):
                rec["provenance"].append(c["_prov"])
        for p in cand.get("people", []):
            key = _norm_key(p.get("name", ""))
            if not key:
                continue
            rec = people.setdefault(key, {"name": p["name"], "roles": [], "provenance": []})
            for r in p.get("roles", []):
                if r not in rec["roles"]:
                    rec["roles"].append(r)
            if p.get("_prov"):
                rec["provenance"].append(p["_prov"])

    return {"churches": list(churches.values()), "people": list(people.values())}
