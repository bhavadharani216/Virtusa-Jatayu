"""Run the TruthGuard evaluation benchmark against the local llama.cpp server."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import AppSettings, get_settings
from src.answer import TruthGuardService
from src.evaluation import TruthGuardEvaluator
from src.llm import LLMError


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TruthGuard Evaluation Benchmark")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "data" / "evaluation" / "truthguard_eval_dataset.json",
        help="Path to the evaluation JSON dataset.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of repeated runs per case to measure consistency.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "evaluation" / "evaluation_report.json",
        help="Path to write measured evaluation report JSON.",
    )
    args = parser.parse_args()

    base_settings = get_settings()
    with tempfile.TemporaryDirectory(prefix="truthguard_eval_") as tmp_dir:
        tmp = Path(tmp_dir)
        eval_settings = AppSettings(
            base_dir=base_settings.base_dir,
            data_dir=tmp / "data",
            uploads_dir=tmp / "data" / "uploads",
            sample_docs_dir=tmp / "data" / "sample_documents",
            processed_dir=tmp / "data" / "processed",
            evaluation_dir=base_settings.evaluation_dir,
            chroma_dir=tmp / "data" / "chroma_db",
            db_path=tmp / "data" / "truthguard_eval.db",
            logs_dir=tmp / "logs",
            llm=base_settings.llm,
        )
        service = TruthGuardService(settings=eval_settings)

        try:
            conn_info = service.llm_client.check_connection()
        except LLMError as exc:
            print(f"[OFFLINE] Cannot run live evaluation: {exc}")
            return 1

        if not conn_info.get("model_available"):
            print(
                f"[MISSING MODEL] No model is loaded on llama.cpp server for '{service.settings.llm.model_name}'."
            )
            return 2

        evaluator = TruthGuardEvaluator(settings=eval_settings)
        report = evaluator.evaluate(
            service=service,
            dataset_path=args.dataset,
            repeat_runs=args.repeats,
        )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")

        print(f"Model Evaluated               : {report.model_name}")
        print(f"Total Evaluations             : {report.total_cases}")
        print(f"Resolution Accuracy           : {report.resolution_accuracy:.1%}")
        print(f"Contradiction Detection Acc.  : {report.contradiction_detection_accuracy:.1%}")
        print(f"Staleness Detection Acc.      : {report.staleness_detection_accuracy:.1%}")
        print(f"Citation Correctness          : {report.citation_correctness:.1%}")
        print(f"Evidence Faithfulness         : {report.evidence_faithfulness_rate:.1%}")
        print(f"Structured Output Validity    : {report.structured_output_validity_rate:.1%}")
        print(f"Mean / P95 Latency (ms)       : {report.mean_latency_ms} / {report.p95_latency_ms}")
        print(f"Peak RAM (MB)                 : {report.peak_ram_mb}")
        print(f"Saved report to               : {args.output}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
