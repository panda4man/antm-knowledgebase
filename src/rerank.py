from __future__ import annotations

import re
import time

import httpx

from src.config import settings
from src.store import SearchHit


class RerankError(RuntimeError):
    pass


_INT_RE = re.compile(r"\d+")

_SYSTEM_PROMPT = (
    "You are a search-result reranker. Given a question and numbered passages, "
    "reorder the passages from most to least relevant for answering the question. "
    "Output ONLY the passage numbers in the new order, comma-separated "
    "(e.g. 3,1,2). Include every number exactly once. No other text."
)


def _parse_order(text: str, n: int) -> list[int]:
    """Repair a model's ordering response into a full permutation of 1..n.

    Keeps in-range integers in first-seen order, drops out-of-range and
    duplicates, then appends any numbers the model omitted in their original
    order. Garbage in -> identity order out, so reranking never loses or
    duplicates a hit.
    """
    order: list[int] = []
    seen: set[int] = set()
    for m in _INT_RE.finditer(text):
        i = int(m.group())
        if 1 <= i <= n and i not in seen:
            seen.add(i)
            order.append(i)
    for i in range(1, n + 1):
        if i not in seen:
            order.append(i)
    return order


class RerankClient:
    """Listwise LLM reranker over the remote Ollama chat endpoint.

    Mirrors EmbedClient: httpx client, retry with exponential backoff,
    context-manager friendly. One chat call reorders the candidate set.
    """

    def __init__(
        self,
        url: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
        candidate_chars: int = 600,
    ) -> None:
        self.url = (url or settings.OLLAMA_LM_URL).rstrip("/")
        self.model = model or settings.RERANK_MODEL or settings.LM_MODEL
        self.max_retries = max_retries
        self.candidate_chars = candidate_chars
        self._client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "RerankClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _build_prompt(self, question: str, hits: list[SearchHit]) -> str:
        blocks = []
        for i, h in enumerate(hits, 1):
            snippet = " ".join(h.chunk_text.split())[: self.candidate_chars]
            blocks.append(f"[{i}] {snippet}")
        passages = "\n\n".join(blocks)
        return f"Question: {question}\n\nPassages:\n\n{passages}"

    def _rank_text(self, question: str, hits: list[SearchHit]) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": self._build_prompt(question, hits)},
            ],
            "stream": False,
            "options": {"temperature": 0},
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(f"{self.url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
                return data.get("message", {}).get("content", "")
            except (httpx.HTTPError, ValueError) as e:
                last_err = e
                if attempt == self.max_retries - 1:
                    break
                time.sleep(2**attempt)
        raise RerankError(f"rerank failed after {self.max_retries} attempts: {last_err}")

    def rerank(self, question: str, hits: list[SearchHit]) -> list[SearchHit]:
        """rerank_fn-shaped entry point: reorder hits most->least relevant."""
        if len(hits) <= 1:
            return hits
        order = _parse_order(self._rank_text(question, hits), len(hits))
        return [hits[i - 1] for i in order]
