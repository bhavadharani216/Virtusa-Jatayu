"""Evaluation suite and metrics calculator for TruthGuard and its primary LLM."""

from __future__ import annotations

import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
from pydantic import BaseModel, Field

from config.settings import AppSettings, get_settings
from src.answer import TruthGuardService
from src.llm import LLMError, LLMTimeoutError


class EvaluationCase(BaseModel):
    """Single labelled test case in the TruthGuard evaluation dataset."""

    case_id: str
    category: str
    question: str
    user_applicability: str | None = None
    expected_status: str
    expected_primary_doc: str | None = None
    expected_answer_contains: str | None = None
    expected_conflicts_detected: bool = False
    expected_staleness_detected: bool = False


class CaseEvaluationResult(BaseModel):
    """Measured outcome for one evaluation case."""

    case_id: str
    category: str
    expected_status: str
    actual_status: str | None = None
    status_correct: bool = False
    citation_correct: bool = False
    answer_keyword_matched: bool = False
    contradiction_correct: bool = False
    staleness_correct: bool = False
    faithful_citations: bool = True
    structured_output_valid: bool = True
    timed_out: bool = False
    error_message: str | None = None
    latency_ms: float = 0.0


class EvaluationReport(BaseModel):
    """Aggregated reasoning, performance, reliability, and resource metrics."""

    model_name: str
    evaluated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    corpus_doc_count: int = 0
    corpus_chunk_count: int = 0
    total_cases: int = 0
    repeat_runs: int = 1

    # Reasoning & Verification Metrics
    resolution_accuracy: float = 0.0
    contradiction_detection_accuracy: float = 0.0
    staleness_detection_accuracy: float = 0.0
    citation_correctness: float = 0.0
    answer_match_rate: float = 0.0
    evidence_faithfulness_rate: float = 0.0
    structured_output_validity_rate: float = 0.0

    # Performance & Resource Metrics
    mean_latency_ms: float = 0.0
    median_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    throughput_qps: float = 0.0
    peak_ram_mb: float = 0.0
    avg_cpu_percent: float = 0.0
    gpu_vram_note: str = "N/A (No CUDA GPU detected)"

    # Reliability Metrics
    consistency_rate: float = 1.0
    invalid_response_count: int = 0
    timeout_count: int = 0
    error_count: int = 0

    case_results: list[CaseEvaluationResult] = Field(default_factory=list)


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear percentile over a non-empty sorted list of floats."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    fraction = rank - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * fraction


class TruthGuardEvaluator:
    """Runs labelled benchmark evaluations against a TruthGuardService instance."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    @staticmethod
    def load_dataset(dataset_path: Path) -> tuple[list[dict[str, str]], list[EvaluationCase]]:
        """Load synthetic corpus documents and labelled cases from JSON."""
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
        documents = raw.get("documents", [])
        cases = [EvaluationCase.model_validate(item) for item in raw.get("cases", [])]
        return documents, cases

    def evaluate(
        self,
        service: TruthGuardService,
        dataset_path: Path,
        repeat_runs: int = 1,
    ) -> EvaluationReport:
        """Ingest benchmark documents and measure accuracy, latency, and resource usage."""
        documents, cases = self.load_dataset(dataset_path)

        # Ingest & index all benchmark documents cleanly
        for doc in documents:
            service.ingest_and_index_bytes(
                filename=doc["filename"],
                content_bytes=doc["content"].encode("utf-8"),
                save_upload=False,
            )

        corpus_docs = service.repository.list_documents()
        corpus_chunks = service.repository.get_chunks()

        process = psutil.Process()
        process.cpu_percent(interval=None)  # prime CPU measurement
        peak_ram_mb = process.memory_info().rss / (1024 * 1024)
        cpu_samples: list[float] = []

        results: list[CaseEvaluationResult] = []
        latencies_ms: list[float] = []
        statuses_by_case: dict[str, list[str]] = {c.case_id: [] for c in cases}

        invalid_count = 0
        timeout_count = 0
        error_count = 0
        eval_wall_start = time.perf_counter()

        for _ in range(max(1, repeat_runs)):
            for case in cases:
                start = time.perf_counter()
                try:
                    resp = service.ask(
                        question=case.question,
                        user_applicability=case.user_applicability,
                    )
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    latencies_ms.append(elapsed_ms)

                    res = resp.resolution
                    ver = resp.verification_report
                    statuses_by_case[case.case_id].append(res.status)

                    status_ok = res.status == case.expected_status
                    citation_ok = (
                        res.primary_source_doc_name == case.expected_primary_doc
                        if case.expected_primary_doc is not None
                        else res.primary_source_doc_name is None
                    )
                    keyword_ok = (
                        case.expected_answer_contains.lower() in res.final_answer.lower()
                        if case.expected_answer_contains
                        else True
                    )
                    conflict_ok = ver.conflicts_detected == case.expected_conflicts_detected
                    staleness_ok = ver.staleness_detected == case.expected_staleness_detected

                    # Faithfulness: no SUPPORTED claim may lack verified source docs
                    faithful = all(
                        bool(c.supporting_doc_names or c.supporting_chunk_ids)
                        for c in ver.claim_verifications
                        if c.status == "SUPPORTED"
                    )

                    results.append(
                        CaseEvaluationResult(
                            case_id=case.case_id,
                            category=case.category,
                            expected_status=case.expected_status,
                            actual_status=res.status,
                            status_correct=status_ok,
                            citation_correct=citation_ok,
                            answer_keyword_matched=keyword_ok,
                            contradiction_correct=conflict_ok,
                            staleness_correct=staleness_ok,
                            faithful_citations=faithful,
                            structured_output_valid=True,
                            latency_ms=round(elapsed_ms, 2),
                        )
                    )
                except LLMTimeoutError as exc:
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    latencies_ms.append(elapsed_ms)
                    timeout_count += 1
                    error_count += 1
                    results.append(
                        CaseEvaluationResult(
                            case_id=case.case_id,
                            category=case.category,
                            expected_status=case.expected_status,
                            structured_output_valid=False,
                            timed_out=True,
                            error_message=str(exc),
                            latency_ms=round(elapsed_ms, 2),
                        )
                    )
                except LLMError as exc:
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    latencies_ms.append(elapsed_ms)
                    invalid_count += 1
                    error_count += 1
                    results.append(
                        CaseEvaluationResult(
                            case_id=case.case_id,
                            category=case.category,
                            expected_status=case.expected_status,
                            structured_output_valid=False,
                            error_message=str(exc),
                            latency_ms=round(elapsed_ms, 2),
                        )
                    )

                current_ram = process.memory_info().rss / (1024 * 1024)
                peak_ram_mb = max(peak_ram_mb, current_ram)
                cpu_samples.append(process.cpu_percent(interval=None))

        total_wall_s = max(time.perf_counter() - eval_wall_start, 1e-6)
        n = max(len(results), 1)
        sorted_lat = sorted(latencies_ms)

        # Consistency across repeat runs
        consistent_cases = sum(
            1 for vals in statuses_by_case.values() if len(set(vals)) <= 1
        )
        consistency_rate = consistent_cases / max(len(cases), 1)

        # Check CUDA availability honestly
        gpu_note = "N/A (No CUDA GPU detected)"
        try:
            import torch

            if torch.cuda.is_available():
                vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                gpu_note = f"{vram_mb:.1f} MB allocated"
        except Exception:
            pass

        return EvaluationReport(
            model_name=service.settings.llm.model_name,
            corpus_doc_count=len(corpus_docs),
            corpus_chunk_count=len(corpus_chunks),
            total_cases=len(results),
            repeat_runs=repeat_runs,
            resolution_accuracy=round(sum(r.status_correct for r in results) / n, 4),
            contradiction_detection_accuracy=round(
                sum(r.contradiction_correct for r in results) / n, 4
            ),
            staleness_detection_accuracy=round(
                sum(r.staleness_correct for r in results) / n, 4
            ),
            citation_correctness=round(sum(r.citation_correct for r in results) / n, 4),
            answer_match_rate=round(
                sum(r.answer_keyword_matched for r in results) / n, 4
            ),
            evidence_faithfulness_rate=round(
                sum(r.faithful_citations for r in results) / n, 4
            ),
            structured_output_validity_rate=round(
                sum(r.structured_output_valid for r in results) / n, 4
            ),
            mean_latency_ms=round(statistics.mean(sorted_lat), 2) if sorted_lat else 0.0,
            median_latency_ms=round(statistics.median(sorted_lat), 2) if sorted_lat else 0.0,
            p95_latency_ms=round(_percentile(sorted_lat, 95), 2),
            p99_latency_ms=round(_percentile(sorted_lat, 99), 2),
            throughput_qps=round(len(results) / total_wall_s, 3),
            peak_ram_mb=round(peak_ram_mb, 2),
            avg_cpu_percent=round(statistics.mean(cpu_samples), 2) if cpu_samples else 0.0,
            gpu_vram_note=gpu_note,
            consistency_rate=round(consistency_rate, 4),
            invalid_response_count=invalid_count,
            timeout_count=timeout_count,
            error_count=error_count,
            case_results=results,
        )
