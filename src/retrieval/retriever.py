"""Agent 1: Hybrid Retriever Agent combining semantic (ChromaDB) and keyword (BM25) search."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from config.settings import AppSettings, get_settings
from src.ingestion.chunker import DocumentChunk
from src.ingestion.metadata_manager import DocumentMetadata, MetadataRepository
from src.retrieval.embeddings import EmbeddingProvider, SentenceTransformerEmbeddings
from src.retrieval.keyword_search import BM25KeywordSearch
from src.retrieval.vector_store import ChromaVectorStore
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class RetrievedEvidence(BaseModel):
    """A retrieved passage enriched with authoritative source metadata and scores."""

    chunk_id: str
    doc_id: str
    doc_name: str
    doc_type: str = "other"
    version: str | None = None
    publication_date: str | None = None
    effective_date: str | None = None
    source_info: str | None = None
    authority_level: str = "unknown"
    applicability: str | None = None
    supersedes: list[str] = Field(default_factory=list)
    text: str
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    combined_score: float = 0.0
    retrieval_method: Literal["hybrid", "semantic", "keyword"] = "hybrid"


class RetrieverAgent:
    """Agent 1: Searches documents using hybrid semantic + BM25 retrieval."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        repository: MetadataRepository | None = None,
        embedder: EmbeddingProvider | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.repository = repository or MetadataRepository(self.settings.db_path)
        self.embedder = embedder or SentenceTransformerEmbeddings(
            model_name=self.settings.embedding_model
        )
        self.vector_store = vector_store or ChromaVectorStore(
            persist_directory=self.settings.chroma_dir
        )
        self._bm25 = BM25KeywordSearch(self.repository.get_chunks())

    def refresh_keyword_index(self) -> None:
        """Rebuild the in-memory BM25 index from SQLite chunks."""
        chunks = self.repository.get_chunks()
        self._bm25.build_index(chunks)

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Embed and index new or updated chunks into ChromaDB and BM25."""
        if not chunks:
            return 0
        embeddings = self.embedder.embed_texts([chunk.text for chunk in chunks])
        self.vector_store.upsert_chunks(chunks, embeddings)
        self.refresh_keyword_index()
        logger.info("Indexed %d chunk(s) into ChromaDB and BM25.", len(chunks))
        return len(chunks)

    def remove_document(self, doc_id: str) -> None:
        """Remove a document's chunks from ChromaDB and refresh BM25."""
        self.vector_store.delete_by_doc_id(doc_id)
        self.refresh_keyword_index()

    def rebuild_index_from_repository(self) -> int:
        """Re-index all chunks currently stored in SQLite."""
        self.vector_store.reset()
        chunks = self.repository.get_chunks()
        if not chunks:
            self.refresh_keyword_index()
            return 0
        return self.index_chunks(chunks)

    def _build_evidence(
        self,
        chunk_id: str,
        doc_id: str,
        text: str,
        fallback_meta: dict,
        doc_cache: dict[str, DocumentMetadata | None],
        semantic_score: float,
        keyword_score: float,
        combined_score: float,
        method: Literal["hybrid", "semantic", "keyword"],
    ) -> RetrievedEvidence:
        if doc_id not in doc_cache:
            doc_cache[doc_id] = self.repository.get_document(doc_id)
        doc_meta = doc_cache[doc_id]

        if doc_meta is not None:
            return RetrievedEvidence(
                chunk_id=chunk_id,
                doc_id=doc_id,
                doc_name=doc_meta.doc_name,
                doc_type=doc_meta.doc_type,
                version=doc_meta.version,
                publication_date=doc_meta.publication_date,
                effective_date=doc_meta.effective_date,
                source_info=doc_meta.source_info,
                authority_level=doc_meta.authority_level,
                applicability=doc_meta.applicability,
                supersedes=list(doc_meta.supersedes),
                text=text,
                semantic_score=round(semantic_score, 4),
                keyword_score=round(keyword_score, 4),
                combined_score=round(combined_score, 4),
                retrieval_method=method,
            )

        raw_sup = str(fallback_meta.get("supersedes", "") or "")
        sup_list = [s.strip() for s in raw_sup.split(",") if s.strip()]
        return RetrievedEvidence(
            chunk_id=chunk_id,
            doc_id=doc_id,
            doc_name=str(fallback_meta.get("doc_name", doc_id)),
            doc_type=str(fallback_meta.get("doc_type", "other")),
            version=fallback_meta.get("version") or None,
            publication_date=fallback_meta.get("publication_date") or None,
            effective_date=fallback_meta.get("effective_date") or None,
            source_info=fallback_meta.get("source_info") or None,
            authority_level=str(fallback_meta.get("authority_level", "unknown")),
            applicability=fallback_meta.get("applicability") or None,
            supersedes=sup_list,
            text=text,
            semantic_score=round(semantic_score, 4),
            keyword_score=round(keyword_score, 4),
            combined_score=round(combined_score, 4),
            retrieval_method=method,
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedEvidence]:
        """Retrieve relevant passages using hybrid semantic + BM25 scoring with relevance gating."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query cannot be empty.")

        if doc_ids is not None and len(doc_ids) == 0:
            return []

        limit = top_k or self.settings.retrieval_top_k
        candidate_k = max(limit * 2, 10)

        # 1. Semantic search via ChromaDB (optionally scoped to doc_ids)
        query_vector = self.embedder.embed_query(cleaned_query)
        vector_matches = self.vector_store.query(
            query_vector, top_k=candidate_k, doc_ids=doc_ids
        )

        # 2. Keyword search via BM25 (keep BM25 synced with SQLite and same doc_ids scope)
        self.refresh_keyword_index()
        keyword_matches = self._bm25.search(
            cleaned_query, top_k=candidate_k, doc_ids=doc_ids
        )

        # Require a non-trivial denominator so tiny boilerplate overlaps (e.g. raw BM25=0.38 on "policy")
        # do not normalize up to 1.0 and mimic a strong domain keyword match.
        max_bm25 = max((m.score for m in keyword_matches), default=0.0)
        bm25_denom = max(max_bm25, self.settings.min_bm25_raw_score)

        merged: dict[str, dict] = {}
        for vm in vector_matches:
            merged[vm.chunk_id] = {
                "doc_id": vm.doc_id,
                "text": vm.text,
                "meta": vm.metadata,
                "sem": vm.score,
                "kw": 0.0,
                "raw_kw": 0.0,
                "has_sem": True,
                "has_kw": False,
            }

        for km in keyword_matches:
            norm_kw = (km.score / bm25_denom) if max_bm25 > 0 else 0.0
            cid = km.chunk.chunk_id
            if cid in merged:
                merged[cid]["kw"] = norm_kw
                merged[cid]["raw_kw"] = km.score
                merged[cid]["has_kw"] = True
            else:
                merged[cid] = {
                    "doc_id": km.chunk.doc_id,
                    "text": km.chunk.text,
                    "meta": km.chunk.metadata,
                    "sem": 0.0,
                    "kw": norm_kw,
                    "raw_kw": km.score,
                    "has_sem": False,
                    "has_kw": True,
                }

        w_sem = self.settings.semantic_weight
        w_kw = self.settings.keyword_weight
        min_sem = self.settings.min_semantic_relevance
        min_comb = self.settings.min_combined_relevance
        min_raw_bm25 = self.settings.min_bm25_raw_score
        doc_cache: dict[str, DocumentMetadata | None] = {}

        results: list[RetrievedEvidence] = []
        for chunk_id, entry in merged.items():
            combined = w_sem * entry["sem"] + w_kw * entry["kw"]
            # Two-signal relevance safeguard:
            # 1) Strong domain keyword hits (raw BM25 >= 1.0) pass when combined meets floor, OR
            # 2) Semantic-only / weak-BM25 hits must exceed validated semantic & combined floors
            #    so off-topic corpora (e.g. HR leave queried for meal allowance) yield Insufficient Evidence.
            has_strong_kw = entry["raw_kw"] >= min_raw_bm25
            has_strong_sem = entry["sem"] >= min_sem
            if not (has_strong_kw or has_strong_sem) or combined < min_comb:
                continue

            if entry["has_sem"] and entry["has_kw"]:
                method: Literal["hybrid", "semantic", "keyword"] = "hybrid"
            elif entry["has_sem"]:
                method = "semantic"
            else:
                method = "keyword"

            results.append(
                self._build_evidence(
                    chunk_id=chunk_id,
                    doc_id=entry["doc_id"],
                    text=entry["text"],
                    fallback_meta=entry["meta"],
                    doc_cache=doc_cache,
                    semantic_score=entry["sem"],
                    keyword_score=entry["kw"],
                    combined_score=combined,
                    method=method,
                )
            )

        results.sort(key=lambda item: item.combined_score, reverse=True)
        if results:
            best_score = results[0].combined_score
            if best_score > 0:
                # Filter out weak off-topic chunks sharing only generic words ("days", "employees")
                min_relative = 0.48 * best_score
                results = [r for r in results if r.combined_score >= min_relative]

        logger.info("Retrieved %d evidence chunk(s) for query.", len(results[:limit]))
        return results[:limit]
