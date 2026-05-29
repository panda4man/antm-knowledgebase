from __future__ import annotations

import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from src import sparse
from src.config import settings


_NAMESPACE = uuid.UUID("a3f5b8e2-1d4c-4e6a-9b2f-7c8d9e0a1b2c")

# Named vectors in the collection. Dense = semantic (Ollama embeddings),
# bm25 = lexical sparse vector for hybrid retrieval.
DENSE = "dense"
SPARSE = "bm25"


@dataclass
class SearchHit:
    url: str
    title: str
    chunk_text: str
    score: float


def point_id(url: str, chunk_index: int) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{url}#{chunk_index}"))


class Store:
    def __init__(self, url: str | None = None, collection: str | None = None) -> None:
        self.collection = collection or settings.QDRANT_COLLECTION
        self.client = QdrantClient(url=url or settings.QDRANT_URL)
        self._idf: dict[str, float] | None = None

    def ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing:
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                DENSE: qm.VectorParams(
                    size=settings.EMBED_DIM,
                    distance=qm.Distance.COSINE,
                )
            },
            sparse_vectors_config={SPARSE: qm.SparseVectorParams()},
        )
        for field in ("url", "content_hash", "source"):
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name=field,
                field_schema=qm.PayloadSchemaType.KEYWORD,
            )

    def existing_hash(self, pid: str) -> str | None:
        res = self.client.retrieve(
            collection_name=self.collection,
            ids=[pid],
            with_payload=True,
            with_vectors=False,
        )
        if not res:
            return None
        payload = res[0].payload or {}
        return payload.get("content_hash")

    def upsert(
        self,
        pid: str,
        vector: list[float],
        url: str,
        title: str,
        chunk_text: str,
        content_hash: str,
        chunk_index: int,
        source: str = "site",
    ) -> None:
        sparse_idx, sparse_val = sparse.doc_vector(chunk_text)
        point = qm.PointStruct(
            id=pid,
            vector={
                DENSE: vector,
                SPARSE: qm.SparseVector(indices=sparse_idx, values=sparse_val),
            },
            payload={
                "url": url,
                "title": title,
                "chunk_text": chunk_text,
                "content_hash": content_hash,
                "chunk_index": chunk_index,
                "source": source,
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        self.client.upsert(collection_name=self.collection, points=[point])

    @staticmethod
    def _source_filter(source: str | None) -> qm.Filter | None:
        if source is None:
            return None
        if source == "site":
            # Site points ingested before the `source` field existed have no
            # source key; treat a missing source as "site" so they still match.
            return qm.Filter(
                should=[
                    qm.FieldCondition(key="source", match=qm.MatchValue(value="site")),
                    qm.IsEmptyCondition(is_empty=qm.PayloadField(key="source")),
                ]
            )
        return qm.Filter(
            must=[qm.FieldCondition(key="source", match=qm.MatchValue(value=source))]
        )

    def _corpus_idf(self) -> dict[str, float]:
        """IDF per token over the whole collection, computed once and cached.

        Cheap for this corpus (~1k chunks). The web server warms it on first
        query; the CLI pays one scroll per run, dwarfed by the LLM call.
        """
        if self._idf is not None:
            return self._idf
        df: Counter[str] = Counter()
        n_docs = 0
        offset = None
        while True:
            batch, offset = self.client.scroll(
                collection_name=self.collection,
                with_payload=["chunk_text"],
                with_vectors=False,
                limit=512,
                offset=offset,
            )
            for p in batch:
                n_docs += 1
                text = (p.payload or {}).get("chunk_text", "")
                for term in set(sparse.tokenize(text)):
                    df[term] += 1
            if offset is None:
                break
        self._idf = {t: sparse.idf(n, n_docs) for t, n in df.items()} if n_docs else {}
        return self._idf

    def search(
        self,
        vector: list[float],
        query_text: str,
        top_k: int,
        source: str | None = None,
    ) -> list[SearchHit]:
        """Hybrid retrieval: fuse dense + BM25 sparse rankings via RRF.

        Falls back to dense-only when the query has no usable lexical terms.
        """
        src_filter = self._source_filter(source)
        sparse_idx, sparse_val = sparse.query_vector(query_text, self._corpus_idf())

        prefetch_limit = max(top_k * 4, 20)
        prefetch = [
            qm.Prefetch(
                query=vector,
                using=DENSE,
                limit=prefetch_limit,
                filter=src_filter,
            )
        ]
        if sparse_idx:
            prefetch.append(
                qm.Prefetch(
                    query=qm.SparseVector(indices=sparse_idx, values=sparse_val),
                    using=SPARSE,
                    limit=prefetch_limit,
                    filter=src_filter,
                )
            )

        res = self.client.query_points(
            collection_name=self.collection,
            prefetch=prefetch,
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        hits: list[SearchHit] = []
        for p in res.points:
            payload = p.payload or {}
            hits.append(
                SearchHit(
                    url=payload.get("url", ""),
                    title=payload.get("title", ""),
                    chunk_text=payload.get("chunk_text", ""),
                    score=float(p.score) if p.score is not None else 0.0,
                )
            )
        return hits

    def count(self) -> int:
        return self.client.count(collection_name=self.collection, exact=True).count
