"""Unit tests for Phase 3 hybrid retrieval (BM25, ChromaDB, and RetrieverAgent)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from config.settings import AppSettings
from scripts.create_sample_data import create_sample_documents
from src.ingestion import IngestionPipeline
from src.retrieval import BM25KeywordSearch, ChromaVectorStore, RetrieverAgent


class DeterministicTopicEmbedder:
    """Fast offline embedder mapping topic keywords into normalized 4D vectors."""

    _TOPICS = (
        ("leave", "carry", "forward", "days", "annual"),
        ("travel", "meal", "allowance", "reimbursed", "domestic"),
        ("security", "password", "vpn", "access"),
        ("policy", "faq", "revision", "supersedes"),
    )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            raw = [
                float(sum(1 for kw in group if kw in lower)) + 0.05
                for group in self._TOPICS
            ]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vectors.append([v / norm for v in raw])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


def _make_test_settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        sample_docs_dir=tmp_path / "data" / "sample_documents",
        processed_dir=tmp_path / "data" / "processed",
        evaluation_dir=tmp_path / "data" / "evaluation",
        chroma_dir=tmp_path / "data" / "chroma_db",
        db_path=tmp_path / "data" / "truthguard.db",
        logs_dir=tmp_path / "logs",
        retrieval_top_k=5,
    )


def test_bm25_keyword_search_matches_exact_terms_and_numbers(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    sample_paths = create_sample_documents(output_dir=settings.sample_docs_dir)
    pipeline = IngestionPipeline(settings=settings)
    for path in sample_paths:
        pipeline.ingest_file(path)

    bm25 = BM25KeywordSearch(pipeline.repository.get_chunks())
    matches = bm25.search("carry forward 12 leave days", top_k=5)
    assert len(matches) >= 3
    matched_names = {m.chunk.metadata["doc_name"] for m in matches}
    assert {
        "HR_Policy_v1.txt",
        "HR_FAQ.txt",
        "HR_Policy_Revision_v2.txt",
    }.issubset(matched_names)


def test_vector_store_upsert_query_and_delete(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    pipeline = IngestionPipeline(settings=settings)
    res = pipeline.ingest_bytes(
        "HR_Policy_v1.txt",
        b"Publication Date: January 2025\nEmployees can carry forward 10 leave days.",
    )

    embedder = DeterministicTopicEmbedder()
    store = ChromaVectorStore(persist_directory=settings.chroma_dir)
    store.upsert_chunks(res.chunks, embedder.embed_texts([c.text for c in res.chunks]))
    assert store.count() == len(res.chunks)

    matches = store.query(embedder.embed_query("leave days carry forward"), top_k=3)
    assert len(matches) == len(res.chunks)
    assert matches[0].metadata["doc_name"] == "HR_Policy_v1.txt"

    store.delete_by_doc_id(res.metadata.doc_id)
    assert store.count() == 0


def test_retriever_agent_retrieves_all_three_leave_docs_with_metadata(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    sample_paths = create_sample_documents(output_dir=settings.sample_docs_dir)
    pipeline = IngestionPipeline(settings=settings)
    for path in sample_paths:
        pipeline.ingest_file(path)

    retriever = RetrieverAgent(
        settings=settings,
        repository=pipeline.repository,
        embedder=DeterministicTopicEmbedder(),
    )
    indexed_count = retriever.rebuild_index_from_repository()
    assert indexed_count >= 5

    evidence = retriever.retrieve("How many leave days can I carry forward?", top_k=5)
    doc_names = {item.doc_name for item in evidence}
    assert {
        "HR_Policy_v1.txt",
        "HR_FAQ.txt",
        "HR_Policy_Revision_v2.txt",
    }.issubset(doc_names)

    by_name = {item.doc_name: item for item in evidence}
    assert by_name["HR_Policy_Revision_v2.txt"].version == "v2"
    assert by_name["HR_Policy_Revision_v2.txt"].publication_date == "2025-03-01"
    assert any("HR Policy v1" in s for s in by_name["HR_Policy_Revision_v2.txt"].supersedes)
    assert by_name["HR_FAQ.txt"].doc_type == "faq"


def test_retriever_agent_retrieves_unresolved_travel_conflict_docs(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    sample_paths = create_sample_documents(output_dir=settings.sample_docs_dir)
    pipeline = IngestionPipeline(settings=settings)
    for path in sample_paths:
        pipeline.ingest_file(path)

    retriever = RetrieverAgent(
        settings=settings,
        repository=pipeline.repository,
        embedder=DeterministicTopicEmbedder(),
    )
    retriever.rebuild_index_from_repository()

    evidence = retriever.retrieve("What is the domestic business travel meal allowance?", top_k=4)
    doc_names = {item.doc_name for item in evidence}
    assert {
        "Travel_Expense_Policy_Global.txt",
        "Travel_Reimbursement_Policy_Corp.txt",
    }.issubset(doc_names)


def test_retriever_agent_reflects_updated_metadata(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    pipeline = IngestionPipeline(settings=settings)
    res = pipeline.ingest_bytes(
        "Policy_Draft.txt",
        b"Employees receive 5 remote work days per month.",
    )

    retriever = RetrieverAgent(
        settings=settings,
        repository=pipeline.repository,
        embedder=DeterministicTopicEmbedder(),
    )
    retriever.index_chunks(res.chunks)

    pipeline.repository.update_document_metadata(
        res.metadata.doc_id,
        {"version": "v4", "authority_level": "authoritative_policy"},
    )
    evidence = retriever.retrieve("remote work days", top_k=2)
    assert evidence[0].version == "v4"
    assert evidence[0].authority_level == "authoritative_policy"


def test_retriever_agent_rejects_empty_query(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    retriever = RetrieverAgent(
        settings=settings,
        embedder=DeterministicTopicEmbedder(),
    )
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


def test_retriever_filters_low_scoring_off_topic_chunks(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    sample_paths = create_sample_documents(output_dir=settings.sample_docs_dir)
    pipeline = IngestionPipeline(settings=settings)
    for path in sample_paths:
        pipeline.ingest_file(path)

    retriever = RetrieverAgent(
        settings=settings,
        repository=pipeline.repository,
        embedder=DeterministicTopicEmbedder(),
    )
    retriever.rebuild_index_from_repository()

    evidence = retriever.retrieve("How many days of leave can employees carry forward?", top_k=6)
    doc_names = {item.doc_name for item in evidence}
    assert {
        "HR_Policy_v1.txt",
        "HR_FAQ.txt",
        "HR_Policy_Revision_v2.txt",
    }.issubset(doc_names)
    assert "Travel_Expense_Policy_Global.txt" not in doc_names
    assert "Travel_Reimbursement_Policy_Corp.txt" not in doc_names


def test_retriever_returns_empty_for_weak_unrelated_evidence(tmp_path: Path) -> None:
    class WeakNoiseEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            # Cosine similarity ~0.35 (mirrors TC01 leave vs meal allowance query without keyword hits)
            return [0.35, math.sqrt(1.0 - 0.35 * 0.35)]

    settings = _make_test_settings(tmp_path)
    pipeline = IngestionPipeline(settings=settings)
    res = pipeline.ingest_bytes(
        "Leave_Policy.txt",
        b"Employees can carry forward 12 unused annual leave days.",
    )
    retriever = RetrieverAgent(
        settings=settings,
        repository=pipeline.repository,
        embedder=WeakNoiseEmbedder(),
    )
    retriever.index_chunks(res.chunks)

    evidence = retriever.retrieve("What is the approved daily meal allowance?")
    assert evidence == []


def test_retriever_doc_ids_filters_semantic_and_bm25_consistently(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    pipeline = IngestionPipeline(settings=settings)
    d_leave = pipeline.ingest_bytes(
        "Policy_Leave.txt",
        b"Employees can carry forward 12 leave days.",
    )
    d_trv_a = pipeline.ingest_bytes(
        "Travel_A.txt",
        b"Domestic business travel meal allowance is up to $60 per day.",
    )
    d_trv_b = pipeline.ingest_bytes(
        "Travel_B.txt",
        b"Domestic business travel meal reimbursement is up to $45 per day.",
    )

    retriever = RetrieverAgent(
        settings=settings,
        repository=pipeline.repository,
        embedder=DeterministicTopicEmbedder(),
    )
    retriever.rebuild_index_from_repository()

    scoped = retriever.retrieve(
        "What is the domestic travel meal allowance?",
        doc_ids=[d_trv_a.metadata.doc_id, d_trv_b.metadata.doc_id],
    )
    assert {e.doc_name for e in scoped} == {"Travel_A.txt", "Travel_B.txt"}
    assert retriever.retrieve("leave days", doc_ids=[]) == []
