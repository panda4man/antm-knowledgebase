from __future__ import annotations

from dataclasses import dataclass

import tiktoken


_ENCODER = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    chunk_index: int
    text: str
    token_count: int


def _token_len(text: str) -> int:
    return len(_ENCODER.encode(text))


def _split_paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in text.split("\n\n")]
    return [p for p in paras if p]


def chunk_text(text: str, size: int, overlap: int) -> list[Chunk]:
    """Greedy paragraph packer with token-window overlap.

    Pack paragraphs until adding the next would exceed `size`.
    Then start a new chunk that begins with the tail `overlap` tokens
    of the previous chunk, preserving continuity across boundaries.
    """
    if size <= 0:
        raise ValueError("size must be > 0")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be in [0, size)")

    paragraphs = _split_paragraphs(text)
    if not paragraphs:
        return []

    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_tokens = 0

    def flush() -> None:
        nonlocal buf, buf_tokens
        if not buf:
            return
        chunk_str = "\n\n".join(buf).strip()
        if not chunk_str:
            buf = []
            buf_tokens = 0
            return
        chunks.append(
            Chunk(chunk_index=len(chunks), text=chunk_str, token_count=_token_len(chunk_str))
        )

        if overlap > 0:
            tail_ids = _ENCODER.encode(chunk_str)[-overlap:]
            tail_text = _ENCODER.decode(tail_ids).strip()
            buf = [tail_text] if tail_text else []
            buf_tokens = _token_len(tail_text) if tail_text else 0
        else:
            buf = []
            buf_tokens = 0

    for para in paragraphs:
        p_tokens = _token_len(para)

        if p_tokens > size:
            flush()
            ids = _ENCODER.encode(para)
            step = size - overlap
            for start in range(0, len(ids), step):
                window = ids[start : start + size]
                if not window:
                    break
                chunks.append(
                    Chunk(
                        chunk_index=len(chunks),
                        text=_ENCODER.decode(window).strip(),
                        token_count=len(window),
                    )
                )
                if start + size >= len(ids):
                    break
            continue

        if buf_tokens + p_tokens > size:
            flush()
        buf.append(para)
        buf_tokens += p_tokens

    flush()
    return chunks
