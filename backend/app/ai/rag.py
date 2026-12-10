"""TF-IDF and cosine-similarity Retrieval-Augmented Generation (RAG) module."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.ai.nlp_utils import normalise_text, split_sentences, tokenise

DEFAULT_KNOWLEDGE_BASE_PATH = (
    Path(__file__).resolve().parents[2] / "resources" / "knowledge_base.json"
)

REQUIRED_RESOURCE_FIELDS = (
    "id",
    "title",
    "publisher",
    "category",
    "source_url",
    "content",
    "verification_date",
    "review_status",
)


@dataclass(frozen=True)
class RagIndex:
    """Cached TF-IDF index over chunked verified psychological resources."""

    chunks: tuple[dict[str, Any], ...]
    vectorizer: TfidfVectorizer | None
    matrix: Any  # scipy sparse matrix or None


_INDEX_CACHE: dict[str, tuple[int, RagIndex]] = {}


def _is_valid_http_url(url: Any) -> bool:
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _validate_resource_entry(entry: Any) -> dict[str, Any] | None:
    """Validate metadata and verification status of a single resource document."""
    if not isinstance(entry, dict):
        return None

    for field in REQUIRED_RESOURCE_FIELDS:
        val = entry.get(field)
        if not isinstance(val, str) or not val.strip():
            return None

    if entry["review_status"].strip().lower() != "verified":
        return None

    if not _is_valid_http_url(entry["source_url"]):
        return None

    cleaned_content = normalise_text(entry["content"])
    if len(cleaned_content.split()) < 10:
        return None

    return {
        "id": entry["id"].strip(),
        "title": normalise_text(entry["title"]),
        "publisher": normalise_text(entry["publisher"]),
        "category": normalise_text(entry["category"], lowercase=True),
        "source_url": entry["source_url"].strip(),
        "content": cleaned_content,
        "verification_date": entry["verification_date"].strip(),
        "review_status": "verified",
    }


def load_resources(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load and validate verified psychological resources from JSON."""
    target = Path(path) if path is not None else DEFAULT_KNOWLEDGE_BASE_PATH
    if not target.exists() or not target.is_file():
        return []

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    if not isinstance(raw, list):
        return []

    valid: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in raw:
        cleaned = _validate_resource_entry(item)
        if cleaned is None:
            continue
        if cleaned["id"] in seen_ids:
            continue
        seen_ids.add(cleaned["id"])
        valid.append(cleaned)
    return valid


def chunk_resources(
    resources: list[dict[str, Any]],
    *,
    target_words: int = 150,
    max_words: int = 230,
) -> list[dict[str, Any]]:
    """Split verified resource documents into meaningful 100-230 word chunks."""
    chunks: list[dict[str, Any]] = []
    for doc in resources:
        validated = _validate_resource_entry(doc)
        if validated is None:
            continue
        sentences = split_sentences(validated["content"])
        if not sentences:
            continue

        total_words = sum(len(s.split()) for s in sentences)
        if total_words <= max_words:
            chunks.append(
                {
                    "chunk_id": f"{validated['id']}__0",
                    "resource_id": validated["id"],
                    "title": validated["title"],
                    "url": validated["source_url"],
                    "category": validated["category"],
                    "publisher": validated["publisher"],
                    "text": validated["content"],
                }
            )
            continue

        current_parts: list[str] = []
        current_count = 0
        chunk_idx = 0

        for sentence in sentences:
            s_words = len(sentence.split())
            if current_parts and current_count + s_words > target_words and current_count >= 90:
                chunks.append(
                    {
                        "chunk_id": f"{validated['id']}__{chunk_idx}",
                        "resource_id": validated["id"],
                        "title": validated["title"],
                        "url": validated["source_url"],
                        "category": validated["category"],
                        "publisher": validated["publisher"],
                        "text": " ".join(current_parts),
                    }
                )
                chunk_idx += 1
                # Keep one-sentence overlap to preserve surrounding context
                overlap = current_parts[-1]
                current_parts = [overlap, sentence]
                current_count = len(overlap.split()) + s_words
            else:
                current_parts.append(sentence)
                current_count += s_words

        if current_parts:
            chunks.append(
                {
                    "chunk_id": f"{validated['id']}__{chunk_idx}",
                    "resource_id": validated["id"],
                    "title": validated["title"],
                    "url": validated["source_url"],
                    "category": validated["category"],
                    "publisher": validated["publisher"],
                    "text": " ".join(current_parts),
                }
            )

    return chunks


def _normalise_rag_token(token: str) -> str:
    """Lightweight deterministic inflection reduction while preserving negations."""
    if token in {"not", "no", "never", "cannot", "can't", "don't", "without", "stress", "wellness"}:
        return token
    if len(token) > 5 and token.endswith("ing"):
        stem = token[:-3]
        return stem + "e" if stem.endswith(("breath", "cop", "writ", "mak", "tak", "routin")) else stem
    if len(token) > 5 and token.endswith("ed"):
        stem = token[:-2]
        return stem + "e" if stem.endswith(("stress", "tir", "exhaust")) else stem
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


_RAG_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "i",
        "me",
        "my",
        "myself",
        "we",
        "our",
        "you",
        "your",
        "he",
        "she",
        "they",
        "them",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "can",
        "feel",
        "feeling",
        "just",
        "really",
        "very",
        "too",
        "so",
        "lately",
        "recently",
        "today",
        "next",
        "week",
        "weeks",
        "thing",
        "things",
        "lot",
        "much",
        "more",
        "some",
        "any",
        "what",
        "how",
        "when",
        "why",
        "who",
        "which",
        "get",
        "getting",
        "make",
        "making",
    }
)


def _rag_tokenizer(text: str) -> list[str]:
    """Negation-preserving tokenizer for TF-IDF vectorisation."""
    tokens = tokenise(text, lowercase=True, preserve_negations=True, remove_stopwords=True)
    return [
        _normalise_rag_token(t)
        for t in tokens
        if t not in _RAG_FILLER_WORDS
    ]


def build_index(
    resources: list[dict[str, Any]] | None = None,
    *,
    path: str | Path | None = None,
    use_cache: bool = True,
) -> RagIndex:
    """Build (or return cached) TF-IDF index over verified resource chunks."""
    if resources is None:
        target = Path(path) if path is not None else DEFAULT_KNOWLEDGE_BASE_PATH
        cache_key = str(target.resolve())
        try:
            mtime_ns = target.stat().st_mtime_ns if target.exists() else -1
        except OSError:
            mtime_ns = -1

        if use_cache and cache_key in _INDEX_CACHE:
            cached_mtime, cached_index = _INDEX_CACHE[cache_key]
            if cached_mtime == mtime_ns:
                return cached_index

        loaded = load_resources(target)
        index = _compile_index(loaded)
        if use_cache:
            _INDEX_CACHE[cache_key] = (mtime_ns, index)
        return index

    return _compile_index(resources)


def _compile_index(resources: list[dict[str, Any]]) -> RagIndex:
    chunks = chunk_resources(resources)
    if not chunks:
        return RagIndex(chunks=(), vectorizer=None, matrix=None)

    corpus = [
        f"{c['title']} {c['category'].replace('_', ' ')} {c['text']}"
        for c in chunks
    ]
    vectorizer = TfidfVectorizer(
        tokenizer=_rag_tokenizer,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    try:
        matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return RagIndex(chunks=(), vectorizer=None, matrix=None)

    return RagIndex(chunks=tuple(chunks), vectorizer=vectorizer, matrix=matrix)


def reset_index_cache() -> None:
    """Clear the cached TF-IDF index (useful for tests)."""
    _INDEX_CACHE.clear()


def retrieve(
    query: str,
    top_k: int = 5,
    *,
    min_score: float = 0.05,
    resources: list[dict[str, Any]] | None = None,
    index: RagIndex | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-K verified psychological resource excerpts via TF-IDF cosine similarity."""
    cleaned_query = normalise_text(query)
    if not cleaned_query or top_k <= 0:
        return []

    active_index = index if index is not None else build_index(resources=resources)
    if not active_index.chunks or active_index.vectorizer is None or active_index.matrix is None:
        return []

    query_vec = active_index.vectorizer.transform([cleaned_query])
    if query_vec.nnz == 0:
        return []

    similarities = cosine_similarity(query_vec, active_index.matrix).flatten()
    if not np.any(similarities >= min_score):
        return []

    ranked_indices = np.argsort(similarities)[::-1]
    results: list[dict[str, Any]] = []
    seen_resource_ids: set[str] = set()
    seen_excerpts: set[str] = set()

    for idx in ranked_indices:
        score = float(similarities[int(idx)])
        if score < min_score:
            break
        chunk = active_index.chunks[int(idx)]
        rid = chunk["resource_id"]
        excerpt_key = chunk["text"].strip().lower()
        if rid in seen_resource_ids or excerpt_key in seen_excerpts:
            continue
        seen_resource_ids.add(rid)
        seen_excerpts.add(excerpt_key)
        rounded_score = round(score, 4)
        results.append(
            {
                "title": chunk["title"],
                "url": chunk["url"],
                "excerpt": chunk["text"],
                "relevance_score": rounded_score,
                "score": rounded_score,
                "resource_id": rid,
                "category": chunk["category"],
            }
        )
        if len(results) >= top_k:
            break

    return results
