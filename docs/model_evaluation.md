# TruthGuard – Model & System Evaluation Plan and Results

## 1. Evaluation Objectives

TruthGuard's evaluation harness ([`src/evaluation/evaluator.py`](file:///e:/PROJECTS/Virtusa-Jatayu/src/evaluation/evaluator.py) and [`scripts/run_evaluation.py`](file:///e:/PROJECTS/Virtusa-Jatayu/scripts/run_evaluation.py)) measures five dimensions:

1. **Reasoning & Verification:** Resolution accuracy (`RESOLVED` vs `UNRESOLVED`), contradiction detection accuracy, staleness detection accuracy, citation correctness, evidence faithfulness, and structured JSON validity.
2. **Performance:** Mean, median, P95, and P99 latency (ms), throughput (queries/sec), peak RAM (MB), CPU utilization (%), and CUDA VRAM (when GPU is present).
3. **Reliability:** Repeat-run consistency, invalid JSON rate, timeout count, and unresolved-conflict handling.
4. **Scalability:** Corpus document count, chunk count, and latency scaling.
5. **Cost:** ₹0 per query (100% local `llama.cpp` inference, no paid APIs).

---

## 2. Labelled Evaluation Dataset

Stored at [`data/evaluation/truthguard_eval_dataset.json`](file:///e:/PROJECTS/Virtusa-Jatayu/data/evaluation/truthguard_eval_dataset.json) containing **10 synthetic documents** and **7 labelled cases** (`explicit_supersession`, `unresolved_equal_authority`, `numerical_contradiction_unresolved`, `conditional_applicability`, `conditional_applicability_with_context`, `consistent_single_source`, and `insufficient_evidence`).

---

## 3. Measured Test & Live Integration Results (Honest Reporting)

### A. Automated Test Suite (Mocked `LlamaCppClient` + Offline Embedder)
- **Command:** `.venv\Scripts\python.exe -m pytest tests\ -v`
- **Result:** **51 passed in 23.09s** (0 failures across all 9 test files, including all 12 failure/conflict scenarios and `TruthGuardEvaluator` metrics validation).

### B. Live `llama.cpp` Integration Test (`scripts/check_llm.py` & `scripts/test_live_llama.py`)
- **Server Used:** `E:\PROJECTS\Tools\llama.cpp\llama-server.exe` (`build 12858`, `--ctx-size 4096 --threads 8 -ngl 0 --jinja`)
- **Model Loaded (Approved Local-Laptop Test GGUF):** `E:\PROJECTS\Models\Local-Test\qwen2.5-1.5b-instruct-q4_k_m.gguf` (1065.56 MB)
- **Measured Results:**
  - `check_llm.py`: Reachable (`http://127.0.0.1:8080`), structured JSON output validated (`{"status": "OK", "ready": true}`).
  - **Live Query 1** (*"How many leave days can I carry forward?"*): `status = RESOLVED`, `primary_source = HR_Policy_Revision_v2.txt`, `final_answer = "Employees can carry forward 12 leave days into the next calendar year."`, `conflicts_detected = True`, `staleness_detected = True`, rejected `HR_Policy_v1.txt:SUPERSEDED` and `HR_FAQ.txt:CONTRADICTED`, latency `70,274.94 ms`.
  - **Live Query 2** (*"What is the domestic business travel meal allowance?"*): `status = UNRESOLVED`, `conflicts_detected = True`, reason codes `['UNRESOLVED', 'CONTRADICTED']` (even though the 1.5B Synthesizer guessed `$60 per day`, TruthGuard's deterministic conflict check + Resolution Engine caught the `$60` vs `$45` equal-authority conflict and forced `UNRESOLVED`), latency `37,082.64 ms`.
  - **Evidence Ledger:** Persisted both live records to SQLite (`LIVE INTEGRATION PASS: True`).

### C. Live `openai/gpt-oss-20b` Benchmark Status
- **Status:** **Not yet executed against a live `openai/gpt-oss-20b` GGUF binary.**
- **Reason:** `gpt-oss-20b` (`MXFP4`, ~11.3–12.1 GB) requires ~16–24 GB VRAM or ~24–32 GB system RAM to avoid SSD swapping on this `13.85 GB` usable-RAM laptop (`2.42 GB` free during inspection).
- **No `gpt-oss-20b` benchmark metrics are fabricated or claimed.**

---

## 4. Running the Full Benchmark with `gpt-oss-20b` on Target Hardware

```powershell
# 1. Start llama-server.exe with gpt-oss-20b-mxfp4.gguf on a >=16-32 GB host
& "E:\PROJECTS\Tools\llama.cpp\llama-server.exe" `
  -m "E:\PROJECTS\Models\GPT-OSS-20B\gpt-oss-20b-mxfp4.gguf" `
  --alias "openai/gpt-oss-20b" --host 127.0.0.1 --port 8080 --ctx-size 4096 --jinja

# 2. Verify and run evaluation
.venv\Scripts\python.exe scripts\check_llm.py
.venv\Scripts\python.exe scripts\run_evaluation.py --repeats 3
```
