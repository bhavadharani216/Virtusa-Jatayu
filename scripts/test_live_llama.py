"""Live integration test against a running local llama.cpp server.

Starts no server itself; assumes llama-server.exe is already running at LLAMA_SERVER_URL
(default http://127.0.0.1:8080). Uses an isolated temporary database so workspace data
is not modified.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import AppSettings
from src.answer import TruthGuardService
from src.llm import LLMConfig, LlamaCppClient


def main() -> int:
    with tempfile.TemporaryDirectory(
        prefix="truthguard_live_", ignore_cleanup_errors=True
    ) as tmp_dir:
        tmp = Path(tmp_dir)
        llm_cfg = LLMConfig(
            timeout_seconds=120.0,
            temperature=0.1,
            num_ctx=4096,
            max_tokens=768,
            max_retries=2,
        )
        settings = AppSettings(
            base_dir=PROJECT_ROOT,
            data_dir=tmp / "data",
            uploads_dir=tmp / "data" / "uploads",
            sample_docs_dir=PROJECT_ROOT / "data" / "sample_documents",
            processed_dir=tmp / "data" / "processed",
            evaluation_dir=tmp / "data" / "evaluation",
            chroma_dir=tmp / "data" / "chroma_db",
            db_path=tmp / "data" / "truthguard_live.db",
            logs_dir=tmp / "logs",
            retrieval_top_k=5,
            llm=llm_cfg,
        )

        client = LlamaCppClient(config=llm_cfg)
        health = client.check_connection()
        print("1. Server health:", health)

        basic_reply = client.generate_text(
            system_prompt="You are a concise assistant.",
            user_prompt="Reply with the exact word READY.",
        )
        print("2. Basic prompt reply:", repr(basic_reply.strip()))

        service = TruthGuardService(settings=settings, llm_client=client)
        docs = service.load_sample_dataset()
        print(f"3. Loaded & indexed {len(docs)} synthetic sample documents.")

        # Case A: Resolved Leave Carry-Forward (10 vs 15 vs 12; v2 supersedes v1)
        q1 = "How many leave days can I carry forward?"
        res1 = service.ask(q1)
        print("\n--- LIVE QUERY 1 (Expected: RESOLVED) ---")
        print("Question        :", q1)
        print("Candidate Answer:", res1.synthesizer_output.candidate_answer)
        print("Conflicts Flag  :", res1.verification_report.conflicts_detected)
        print("Staleness Flag  :", res1.verification_report.staleness_detected)
        print("Critic Critique :", res1.verification_report.adversarial_critique)
        print("Final Status    :", res1.resolution.status)
        print("Primary Source  :", res1.resolution.primary_source_doc_name)
        print("Final Answer    :", res1.resolution.final_answer)
        print("Rejected/Flagged:", [
            f"{d.doc_name}:{d.reason_code}"
            for d in res1.resolution.rejected_or_conflicting_sources
        ])
        print("Latency (ms)    :", res1.latency_ms)

        # Case B: Unresolved Travel Meal Allowance ($60 vs $45; equal authority)
        q2 = "What is the domestic business travel meal allowance?"
        res2 = service.ask(q2)
        print("\n--- LIVE QUERY 2 (Expected: UNRESOLVED) ---")
        print("Question        :", q2)
        print("Candidate Answer:", res2.synthesizer_output.candidate_answer)
        print("Conflicts Flag  :", res2.verification_report.conflicts_detected)
        print("Final Status    :", res2.resolution.status)
        print("Final Answer    :", res2.resolution.final_answer)
        print("Reason Codes    :", res2.resolution.reason_codes_summary)
        print("Latency (ms)    :", res2.latency_ms)

        ledger_entries = service.ledger.list_entries()
        print(f"\n4. Ledger persisted {len(ledger_entries)} verification record(s).")

        ok = (
            res1.resolution.status == "RESOLVED"
            and res1.resolution.primary_source_doc_name == "HR_Policy_Revision_v2.txt"
            and "12" in res1.resolution.final_answer
            and res1.verification_report.conflicts_detected is True
            and res1.verification_report.staleness_detected is True
            and res2.resolution.status == "UNRESOLVED"
            and len(ledger_entries) == 2
        )
        print("LIVE INTEGRATION PASS:", ok)
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
