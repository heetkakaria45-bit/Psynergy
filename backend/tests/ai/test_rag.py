"""Unit tests for the TF-IDF RAG system."""

from __future__ import annotations

import json

from app.ai import rag
from app.contracts.schemas import SourceObject


def test_load_resources_loads_verified_knowledge_base() -> None:
    docs = rag.load_resources()
    assert len(docs) >= 15
    assert all(d["review_status"] == "verified" for d in docs)


def test_load_resources_rejects_unverified_and_malformed_entries(tmp_path) -> None:
    sample = [
        {
            "id": "valid_1",
            "title": "Valid Stress Resource",
            "category": "stress_management",
            "publisher": "NHS",
            "source_url": "https://www.nhs.uk/mental-health/",
            "content": "Controlled breathing helps calm the nervous system during moments of everyday stress and overwhelm.",
            "verification_date": "2026-12-10",
            "review_status": "verified",
        },
        {
            "id": "unverified_1",
            "title": "Draft Resource",
            "category": "stress_management",
            "publisher": "Unknown",
            "source_url": "https://example.org",
            "content": "This draft resource is unverified and must never be indexed.",
            "verification_date": "2026-12-10",
            "review_status": "unverified",
        },
        {
            "id": "bad_url",
            "title": "Invalid URL",
            "category": "stress",
            "publisher": "Test",
            "source_url": "not-a-url",
            "content": "Some educational text that lacks a valid HTTP or HTTPS URL.",
            "verification_date": "2026-12-10",
            "review_status": "verified",
        },
    ]
    kb_file = tmp_path / "kb.json"
    kb_file.write_text(json.dumps(sample), encoding="utf-8")

    loaded = rag.load_resources(kb_file)
    assert [d["id"] for d in loaded] == ["valid_1"]


def test_missing_resource_file_returns_empty_list(tmp_path) -> None:
    assert rag.load_resources(tmp_path / "does_not_exist.json") == []


def test_index_is_cached_across_calls() -> None:
    rag.reset_index_cache()
    idx1 = rag.build_index()
    idx2 = rag.build_index()
    assert idx1 is idx2


def test_retrieve_relevant_topics_and_schema() -> None:
    sleep_hits = rag.retrieve("how to fall asleep faster sleep hygiene", top_k=3)
    assert len(sleep_hits) >= 1
    assert sleep_hits[0]["category"] == "sleep_hygiene"
    SourceObject.model_validate(sleep_hits[0])

    breathing_hits = rag.retrieve("diaphragmatic belly breathing exercises for stress", top_k=3)
    assert len(breathing_hits) >= 1
    assert breathing_hits[0]["resource_id"] == "res_001"

    grounding_hits = rag.retrieve("WHO grounding techniques overwhelming feelings", top_k=3)
    assert len(grounding_hits) >= 1
    assert any(h["resource_id"] in {"res_002", "res_003"} for h in grounding_hits)


def test_retrieve_handles_empty_and_irrelevant_queries() -> None:
    assert rag.retrieve("") == []
    assert rag.retrieve("   ") == []
    assert rag.retrieve("supernova astrophysics telescope lasagna recipe", top_k=5) == []


def test_negation_terms_preserved_in_rag_tokenizer() -> None:
    tokens = rag._rag_tokenizer("I am not able to sleep and cannot relax")
    assert "not" in tokens
    assert "cannot" in tokens
