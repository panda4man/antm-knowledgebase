from __future__ import annotations

import time

import httpx

from src.config import settings


class EmbeddingError(RuntimeError):
    pass


class EmbedClient:
    def __init__(
        self,
        url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.url = (url or settings.OLLAMA_EMBED_URL).rstrip("/")
        self.model = model or settings.EMBED_MODEL
        self.max_retries = max_retries
        self._client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "EmbedClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def embed(self, text: str) -> list[float]:
        payload = {"model": self.model, "prompt": text}
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(f"{self.url}/api/embeddings", json=payload)
                resp.raise_for_status()
                data = resp.json()
                vec = data.get("embedding") or data.get("embeddings")
                if vec is None:
                    raise EmbeddingError(f"no embedding in response: {data!r}")
                if isinstance(vec, list) and vec and isinstance(vec[0], list):
                    vec = vec[0]
                return [float(x) for x in vec]
            except (httpx.HTTPError, EmbeddingError, ValueError) as e:
                last_err = e
                if attempt == self.max_retries - 1:
                    break
                time.sleep(2**attempt)
        raise EmbeddingError(f"embed failed after {self.max_retries} attempts: {last_err}")
