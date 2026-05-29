from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import click

from src.config import settings
from src.embed import EmbedClient
from src.store import SearchHit, Store

# A search_fn takes a question and returns ranked SearchHits (best first).
SearchFn = Callable[[str], list[SearchHit]]


@dataclass
class GoldRecord:
    question: str
    relevant_urls: set[str]
    relevant_substrings: list[str] = field(default_factory=list)
    note: str = ""


def load_gold(path: str | Path) -> list[GoldRecord]:
    """Read a gold set from JSONL (one record per line, blank lines ignored)."""
    records: list[GoldRecord] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        records.append(
            GoldRecord(
                question=obj["question"],
                relevant_urls=set(obj.get("relevant_urls", [])),
                relevant_substrings=list(obj.get("relevant_substrings", [])),
                note=obj.get("note", ""),
            )
        )
    return records


def hit_is_relevant(hit: SearchHit, record: GoldRecord) -> bool:
    """A hit is relevant if its URL is labelled, or (if substrings are given)
    its chunk_text contains any labelled substring."""
    if hit.url in record.relevant_urls:
        return True
    return any(s in hit.chunk_text for s in record.relevant_substrings)


def relevant_ranks(relevance: Sequence[bool]) -> list[int]:
    """1-based ranks of the relevant hits in a ranked result list."""
    return [i for i, rel in enumerate(relevance, start=1) if rel]


def recall_at_k(relevance: Sequence[bool], n_relevant: int, k: int) -> float:
    """Fraction of the relevant set retrieved within the top-k.

    n_relevant is the count of distinct relevant targets for the query; for
    URL-keyed gold that is len(relevant_urls). Returns 0.0 when nothing is
    relevant (vacuously, there is nothing to recall)."""
    if n_relevant <= 0:
        return 0.0
    found = sum(1 for rel in relevance[:k] if rel)
    return min(found, n_relevant) / n_relevant


def hit_at_k(relevance: Sequence[bool], k: int) -> bool:
    return any(relevance[:k])


def mrr(relevance: Sequence[bool]) -> float:
    """Reciprocal rank of the first relevant hit (0.0 if none)."""
    ranks = relevant_ranks(relevance)
    return 1.0 / ranks[0] if ranks else 0.0


def evaluate(
    records: Iterable[GoldRecord],
    search_fn: SearchFn,
    k_values: Sequence[int],
) -> dict:
    """Run each gold record through search_fn and aggregate retrieval metrics.

    Returns {"aggregate": {...}, "per_query": [...], "n_queries": int}.
    Records with no relevant targets are scored (recall 0) but flagged.
    """
    k_values = sorted(set(k_values))
    per_query: list[dict] = []

    for rec in records:
        hits = search_fn(rec.question)
        relevance = [hit_is_relevant(h, rec) for h in hits]
        n_relevant = len(rec.relevant_urls) or sum(relevance)
        row = {
            "question": rec.question,
            "n_hits": len(hits),
            "n_relevant": n_relevant,
            "mrr": mrr(relevance),
            "first_relevant_rank": (relevant_ranks(relevance) or [None])[0],
            "recall": {k: recall_at_k(relevance, n_relevant, k) for k in k_values},
            "hit": {k: hit_at_k(relevance, k) for k in k_values},
        }
        per_query.append(row)

    n = len(per_query) or 1
    aggregate = {
        "mrr": sum(r["mrr"] for r in per_query) / n,
        "recall": {
            k: sum(r["recall"][k] for r in per_query) / n for k in k_values
        },
        "hit": {
            k: sum(1 for r in per_query if r["hit"][k]) / n for k in k_values
        },
    }
    return {
        "aggregate": aggregate,
        "per_query": per_query,
        "n_queries": len(per_query),
    }


def build_search_fn(
    *,
    top_k: int,
    source: str | None,
    embed_model: str | None,
    embed_url: str | None,
    collection: str | None,
    rerank_fn: Callable[[str, list[SearchHit]], list[SearchHit]] | None = None,
) -> SearchFn:
    """Live retrieval path, reused verbatim from src/query.py::main.

    rerank_fn is the extension point for a future cross-encoder reranker: it
    receives (question, hits) and returns a reordered list. Default is identity.
    """
    embedder = EmbedClient(url=embed_url, model=embed_model)
    store = Store(collection=collection)

    def search_fn(question: str) -> list[SearchHit]:
        qvec = embedder.embed(question)
        hits = store.search(qvec, question, top_k=top_k, source=source)
        if rerank_fn is not None:
            hits = rerank_fn(question, hits)
        return hits

    return search_fn


def _format_report(results: dict, k_values: Sequence[int]) -> str:
    agg = results["aggregate"]
    lines = [f"queries: {results['n_queries']}", f"MRR:     {agg['mrr']:.3f}", ""]
    header = "k     " + "  ".join(f"R@{k:<5}" for k in k_values)
    lines.append("Recall@k")
    lines.append(header)
    lines.append("      " + "  ".join(f"{agg['recall'][k]:.3f} " for k in k_values))
    lines.append("")
    lines.append("Hit@k")
    lines.append(header)
    lines.append("      " + "  ".join(f"{agg['hit'][k]:.3f} " for k in k_values))
    return "\n".join(lines)


def _rank_value(rank: int | None) -> float:
    """First-relevant rank as a comparable number; missing -> infinity (worst)."""
    return float(rank) if rank else float("inf")


def _format_comparison(current: dict, baseline: dict, k_values: Sequence[int]) -> str:
    """Signed metric deltas (current - baseline) plus per-query rank movement.

    Per-query rows are joined on question text; a lower first_relevant_rank is
    better, so improved means the relevant hit moved up (or appeared)."""
    cur, base = current["aggregate"], baseline["aggregate"]

    def delta(metric: str, k: int) -> float:
        # A baseline reloaded from JSON has string k-keys; current has ints.
        b = base[metric]
        return cur[metric][k] - (b.get(k) if k in b else b[str(k)])

    lines = [
        "",
        "Comparison (current - baseline)",
        f"ΔMRR:    {cur['mrr'] - base['mrr']:+.3f}",
        "",
    ]
    header = "k     " + "  ".join(f"R@{k:<5}" for k in k_values)
    lines.append("ΔRecall@k")
    lines.append(header)
    lines.append("      " + "  ".join(f"{delta('recall', k):+.3f}" for k in k_values))
    lines.append("")
    lines.append("ΔHit@k")
    lines.append(header)
    lines.append("      " + "  ".join(f"{delta('hit', k):+.3f}" for k in k_values))

    base_rank = {r["question"]: r["first_relevant_rank"] for r in baseline["per_query"]}
    improved = regressed = unchanged = 0
    for r in current["per_query"]:
        if r["question"] not in base_rank:
            continue
        c = _rank_value(r["first_relevant_rank"])
        b = _rank_value(base_rank[r["question"]])
        if c < b:
            improved += 1
        elif c > b:
            regressed += 1
        else:
            unchanged += 1
    lines.append("")
    lines.append(
        f"first-relevant rank: {improved} improved, {regressed} regressed, "
        f"{unchanged} unchanged"
    )
    return "\n".join(lines)


@click.command()
@click.option("--gold", "gold_path", default="data/eval/gold.jsonl",
              help="Path to gold JSONL set")
@click.option("--top-k", type=int, default=20,
              help="Hits to retrieve per query (default 20 so R@10 is meaningful)")
@click.option("--k-values", default="1,3,5,10",
              help="Comma-separated k values for Recall@k / Hit@k")
@click.option("--source", type=click.Choice(["site", "newsletter"]), default=None,
              help="Restrict retrieval to one source")
@click.option("--embed-model", default=None, help="Override EMBED_MODEL")
@click.option("--embed-url", default=None, help="Override OLLAMA_EMBED_URL")
@click.option("--collection", default=None,
              help="Override QDRANT_COLLECTION (e.g. an alternate-embedding collection)")
@click.option("--rerank", is_flag=True,
              help="Apply the LLM listwise reranker over retrieved candidates")
@click.option("--rerank-model", default=None,
              help="Override RERANK_MODEL (defaults to LM_MODEL)")
@click.option("--compare", "compare_path", default=None,
              help="Baseline JSON to diff this run against (prints metric deltas)")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table")
@click.option("--verbose", is_flag=True, help="Print per-query rows (table mode)")
def main(
    gold_path: str,
    top_k: int,
    k_values: str,
    source: str | None,
    embed_model: str | None,
    embed_url: str | None,
    collection: str | None,
    rerank: bool,
    rerank_model: str | None,
    compare_path: str | None,
    as_json: bool,
    verbose: bool,
) -> None:
    """Score retrieval quality against a gold question->relevant-URL set."""
    ks = [int(x) for x in k_values.split(",") if x.strip()]
    records = load_gold(gold_path)
    if not records:
        click.echo(f"no gold records in {gold_path}", err=True)
        sys.exit(1)

    rerank_fn = None
    if rerank:
        # Imported lazily so non-rerank runs don't construct the client.
        from src.rerank import RerankClient
        rerank_fn = RerankClient(model=rerank_model).rerank

    search_fn = build_search_fn(
        top_k=top_k,
        source=source,
        embed_model=embed_model,
        embed_url=embed_url,
        collection=collection,
        rerank_fn=rerank_fn,
    )
    results = evaluate(records, search_fn, ks)
    results["config"] = {
        "gold": gold_path,
        "top_k": top_k,
        "k_values": ks,
        "source": source,
        "embed_model": embed_model or settings.EMBED_MODEL,
        "collection": collection or settings.QDRANT_COLLECTION,
        "rerank": rerank,
        "rerank_model": (rerank_model or settings.RERANK_MODEL or settings.LM_MODEL)
        if rerank else None,
    }

    if as_json:
        click.echo(json.dumps(results, indent=2))
        return

    if verbose:
        for r in results["per_query"]:
            click.echo(
                f"  mrr={r['mrr']:.3f} first={r['first_relevant_rank']} "
                f"({r['n_hits']} hits) {r['question']}"
            )
        click.echo("")
    click.echo(_format_report(results, ks))

    if compare_path:
        baseline = json.loads(Path(compare_path).read_text(encoding="utf-8"))
        click.echo(_format_comparison(results, baseline, ks))


if __name__ == "__main__":
    main()
