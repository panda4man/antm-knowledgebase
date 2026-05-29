"""BM25 sparse vectors for hybrid retrieval.

Dense (semantic) search misses factoids whose wording shares no entities with
the query — e.g. the query "how many grandchildren did the James seniors have"
vs. the chunk "We have ten grandchildren so far". Literal term overlap on
"grandchildren" rescues those. We store a BM25-weighted sparse vector per chunk
and fuse it with the dense vector via Reciprocal Rank Fusion in the store.

Design notes:
- The document vector bakes in BM25 term-frequency saturation using a *fixed*
  average document length (``AVGDL``), so each chunk is encodable on its own with
  no corpus pre-pass — important because site and newsletter ingest run as
  separate incremental commands into the same collection.
- The query vector carries IDF weights, computed from the live collection (see
  ``Store``). Score = dot(query_idf, doc_tf_saturation) = BM25. Under RRF only the
  resulting *rank* matters, not the absolute magnitude.
- Token strings hash to uint32 sparse indices (Qdrant requires integer indices).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

K1 = 1.5
B = 0.75
# Approx word-count of a ~500-token chunk. BM25 ranking is robust to avgdl, so a
# constant avoids a corpus-wide length pass at ingest.
AVGDL = 300.0

_TOKEN_RE = re.compile(r"[a-z][a-z']+")

# Compact English stopword set. With IDF on the query side these contribute ~0
# anyway, but dropping them keeps doc vectors small and clean.
_STOP = {
    "the", "a", "an", "and", "or", "but", "if", "of", "to", "in", "on", "for",
    "with", "as", "by", "at", "from", "is", "are", "was", "were", "be", "been",
    "being", "it", "its", "this", "that", "these", "those", "he", "she", "they",
    "we", "you", "i", "his", "her", "their", "our", "your", "my", "me", "him",
    "them", "us", "who", "whom", "which", "what", "when", "where", "why", "how",
    "have", "has", "had", "do", "does", "did", "will", "would", "can", "could",
    "should", "may", "might", "not", "no", "so", "than", "then", "there", "here",
    "all", "any", "some", "such", "into", "out", "up", "down", "over", "about",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOP]


def token_id(token: str) -> int:
    """Stable uint32 index for a token (Qdrant sparse indices are integers)."""
    return int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16)


def doc_vector(text: str) -> tuple[list[int], list[float]]:
    """BM25 term-frequency-saturation vector for a document chunk (no IDF)."""
    toks = tokenize(text)
    if not toks:
        return [], []
    dl = len(toks)
    indices: list[int] = []
    values: list[float] = []
    for term, tf in Counter(toks).items():
        weight = tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / AVGDL))
        indices.append(token_id(term))
        values.append(weight)
    return indices, values


def idf(df: int, n_docs: int) -> float:
    """Probabilistic IDF with the BM25 +1 smoothing (always non-negative)."""
    return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))


def query_vector(text: str, idf_by_token: dict[str, float]) -> tuple[list[int], list[float]]:
    """IDF-weighted query vector. Unknown terms (df==0) are dropped."""
    indices: list[int] = []
    values: list[float] = []
    for term in set(tokenize(text)):
        weight = idf_by_token.get(term)
        if weight:
            indices.append(token_id(term))
            values.append(weight)
    return indices, values
