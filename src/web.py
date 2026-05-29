from __future__ import annotations

from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import settings
from src.embed import EmbedClient
from src import facts as facts_mod
from src.query import _cited_indices, _shorten, generate_answer, retrieve
from src.store import Store

STATIC_DIR = Path(__file__).resolve().parent.parent / "web" / "static"
SNIPPET_CHARS = 400

app = FastAPI(title="Wellspring knowledge base")

# One Store for the process; embedding is per-request via EmbedClient.
_store = Store()


class QueryRequest(BaseModel):
    question: str


class Source(BaseModel):
    n: int
    title: str
    url: str
    score: float
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.post("/api/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    q = req.question.strip()
    if not q:
        return QueryResponse(answer="Please enter a question.", sources=[])

    if (settings.ROUTER_ENABLED and Path(settings.FACTS_DB).exists()
            and facts_mod.route(q) == "structured"):
        conn = facts_mod.connect(settings.FACTS_DB)
        return QueryResponse(answer=facts_mod.answer_structured(q, conn), sources=[])

    with EmbedClient() as embedder:
        hits = retrieve(_store, embedder, q, top_k=settings.TOP_K, source=None)
    if not hits:
        return QueryResponse(answer="Not found in source material.", sources=[])

    try:
        answer = generate_answer(q, hits)
    except httpx.HTTPError as exc:
        return QueryResponse(
            answer=f"Error contacting the language model: {exc}", sources=[]
        )

    cited = _cited_indices(answer, len(hits))
    indices = cited or list(range(1, len(hits) + 1))

    sources = [
        Source(
            n=n,
            title=hits[n - 1].title or hits[n - 1].url,
            url=hits[n - 1].url,
            score=hits[n - 1].score,
            snippet=_shorten(hits[n - 1].chunk_text, SNIPPET_CHARS),
        )
        for n in indices
    ]
    return QueryResponse(answer=answer, sources=sources)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
