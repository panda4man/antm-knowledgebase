from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from src.config import settings


_NAMESPACE = uuid.UUID("a3f5b8e2-1d4c-4e6a-9b2f-7c8d9e0a1b2c")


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

    def ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing:
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=qm.VectorParams(
                size=settings.EMBED_DIM,
                distance=qm.Distance.COSINE,
            ),
        )
        for field in ("url", "content_hash"):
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
        point = qm.PointStruct(
            id=pid,
            vector=vector,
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

    def search(self, vector: list[float], top_k: int) -> list[SearchHit]:
        res = self.client.query_points(
            collection_name=self.collection,
            query=vector,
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
