# Day 02 – TruthGuard Development Log

**Project:** TruthGuard – Adversarial Verification for Multi-Agent Document Q&A  
**Development Day:** Day 2  
**Date:** 1–2 December 2026  
**Repository:** https://github.com/bhavadharani216/Virtusa-Jatayu  
**Local Path:** `E:\PROJECTS\Virtusa-Jatayu`  
**Development Environment:** Windows 11, `.venv` Python 3.12, `llama-server.exe` (`E:\PROJECTS\Tools\llama.cpp\`), temporary local test model `E:\PROJECTS\Models\Local-Test\qwen2.5-1.5b-instruct-q4_k_m.gguf` (`1,117,320,736` bytes; configured primary target remains `openai/gpt-oss-20b`, pending hardware/download).

---

## 1. Objective

Inspect, understand, verify, and harden the Day 1 TruthGuard implementation without rebuilding or replacing the architecture (`llama.cpp` + `openai/gpt-oss-20b` target, zero external APIs, zero Ollama).

---

## 2. Architecture & Component Verification (Task 1 & Task 2)

Inspected the complete 78-file repository, `config/settings.py`, `src/` packages, `ui/` modules, `scripts/`, and `tests/`:

1. **Document Ingestion (`src/ingestion/`, `src/utils/file_validation.py`):** Validates `.pdf`/`.txt` uploads, cleans extracted text (`PyMuPDF` / UTF-8/CP1252), extracts metadata heuristically without fabricating missing values, chunks text (`500` chars / `75` overlap), and persists documents & chunks to SQLite (`MetadataRepository`).
2. **Hybrid Retrieval (`src/retrieval/`):** Combines `SentenceTransformerEmbeddings` (`all-MiniLM-L6-v2`) in ChromaDB (`semantic_weight=0.6`) with `BM25KeywordSearch` (`keyword_weight=0.4`) via `RetrieverAgent`.
3. **Synthesizer Agent (`src/agents/synthesizer.py`):** Generates a preliminary candidate answer and atomic claims from delimited `<retrieved_evidence>` passages and strips fabricated `chunk_id` or `doc_name` values.
4. **Critic / Adversary Agent (`src/agents/critic.py`):** Runs deterministic pre-checks (`detect_numerical_contradictions`, `find_supersession_links`, `analyze_temporal_signals`), queries `llama-server` via `_LLMCriticSchema`, downgrades unbacked `SUPPORTED` claims to `UNSUPPORTED`, and merges conflicts and staleness findings.
5. **Deterministic Resolution Engine (`src/verification/resolution_engine.py`):** Evaluates explicit supersession, applicability scope, formal authority ranking (`authoritative_policy=4`, `memo_guidance=3`, `informational_faq=2`, `unknown=1`, `draft=0`), equal-authority conflicts (`UNRESOLVED`), and supported claims to emit `RESOLVED` or `UNRESOLVED`.
6. **Conflict-Aware Evidence Ledger (`src/ledger/ledger_service.py`):** Persists every run's candidate answer, final verdict, claim statuses, source decisions, reason codes, and latency in SQLite (`evidence_ledger` and `ledger_source_decisions`).
7. **Orchestration & UI (`src/answer/answer_generator.py`, `app.py`, `ui/`):** `TruthGuardService.ask()` executes Agents 1–4 + Ledger sequentially; `app.py` serves all 6 Streamlit pages.

### Tech Stack Status
- **Implemented & Tested:** Python 3.12, Streamlit `1.67.0`, `llama.cpp` (`llama-server.exe`), `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`Q4_K - Medium` GGUF), ChromaDB, `rank-bm25`, SQLite, `sentence-transformers` (`all-MiniLM-L6-v2`), PyMuPDF, Pydantic, HTTPX.
- **Configured & Pending Execution:** `openai/gpt-oss-20b` (`E:\PROJECTS\Models\GPT-OSS-20B` remains empty on this `13.85 GB` usable-RAM laptop; not downloaded or benchmarked live).

---

## 3. Baseline Verification & Bugs Discovered (Tasks 3–6)

Before making code changes, ran full baseline verification against live `llama-server.exe` (`http://127.0.0.1:8080`, `--ctx-size 4096 --threads 8 -ngl 0 --jinja`):

1. **`llama-server` Health & Endpoints (Task 3):**
   - `/health` returned `{'status': 'ok'}`.
   - `/v1/models` returned `n_ctx: 4096`, `ftype: 'Q4_K - Medium'`, and model ID `'E:\\PROJECTS\\Models\\Local-Test\\qwen2.5-1.5b-instruct-q4_k_m.gguf'`.
   - `scripts/check_llm.py` passed (`exit 0`) and `LlamaCppClient.generate_text` returned `'READY'`, though `exact_model_match` reported `False` because the served GGUF path differed from `"openai/gpt-oss-20b"`.
2. **Baseline Pytest Suite:**
   - `.venv\Scripts\python.exe -m pytest tests\ -v` -> **51 passed in 40.86s** (37 unit tests + 14 mocked integration/smoke tests).
3. **Streamlit 6-Page Inspection (Task 4):**
   - `app.py` launched cleanly on `http://localhost:8501`. Because `chrome_devtools` MCP tools were not connected in the agent environment, all 6 pages were exercised via `streamlit.testing.v1.AppTest` (`Load Demo HR Dataset`, page transitions 1–6, Question 1 & 2 submission, Ledger filters).
   - **Found Bug (P1):** Q1 Critic timed out at default `120.0s` inside `AppTest` (caught gracefully as `LLMTimeoutError` by `ui/chat_page.py`, while Q2 took `136.66s`).
   - **Found Issue (P3):** Streamlit `1.67.0` emitted `use_container_width` deprecation warnings across `app.py` and 5 UI pages.
4. **Exact Day 2 Task 5 Live Questions (`AppSettings` default `retrieval_top_k=6`):**
   - **Test Case 1 (`"How many days of leave can employees carry forward?"`) FAILED expected `RESOLVED`:** `RetrieverAgent` included `Travel_Expense_Policy_Global.txt` (`0.341`) and `Travel_Reimbursement_Policy_Corp.txt` (`0.295`) alongside the HR leave docs (`0.841`–`0.731`) because `0.295 >= 0.35 * 0.841`. When Qwen 1.5B Critic returned `claim_verifications=[]`, `ResolutionEngine` kept all `authoritative_policy` documents, saw `$60 vs $45` conflict in the unrelated travel policies, and falsely returned `UNRESOLVED` (**P0**).
   - **Test Case 2 (`"What is the applicable travel allowance?"`) PASSED:** Retrieved the 2 travel policies (`0.749`, `0.449`) and returned `UNRESOLVED` (`['UNRESOLVED', 'CONTRADICTED']`, `42,246.69 ms`).
5. **Retry / Truncation Discovery During Hardening:**
   - Observed `_LLMCriticSchema` failing on verbose Qwen generations when `adversarial_critique` was unbounded (`Unterminated string starting at line 2, col 27`), and `LlamaCppClient.generate_structured()` appending full truncated `raw_content` on each retry until hitting `exceed_context_size_error` (`4146 > 4096`).

---

## 4. Day 2 Fixes Implemented (Task 7)

1. **[P0] Eliminated Cross-Topic Leakage & Empty-Critic Hijacking:**
   - [src/retrieval/retriever.py](src/retrieval/retriever.py): Raised relative noise cutoff from `0.35 * best_score` to `0.48 * best_score` so low-scoring off-topic docs (e.g., `0.341` vs `0.841`) are filtered out while genuine conflicting peers (e.g., `0.449` vs `0.749`) remain intact.
   - [src/verification/resolution_engine.py](src/verification/resolution_engine.py): Added fallback to `synthesizer_output.claims` (`source_doc_names`) when `verification_report.claim_verifications` is empty before considering unrelated `top_authority_docs`.
2. **[P1] Fixed Critic Prompt Size, Timeout, JSON Truncation & Retry Context Overflow:**
   - [src/llm/model_config.py](src/llm/model_config.py) & [.env.example](.env.example): Increased default `TRUTHGUARD_LLM_TIMEOUT` from `120` to `180` seconds for local CPU inference; kept `TRUTHGUARD_LLM_MAX_TOKENS=1024`.
   - [src/agents/prompts.py](src/agents/prompts.py): Compacted `candidate_json` and `signals_json` (`separators=(",", ":")`) in `build_critic_user_prompt()` and added concise output guidance.
   - [src/agents/critic.py](src/agents/critic.py): Bounded `_LLMCriticSchema.adversarial_critique` with `Field(default="", max_length=400)` to prevent runaway GBNF generation inside a single string.
   - [src/llm/llama_client.py](src/llm/llama_client.py): Bounded retry history in `generate_structured()` to `[messages[0], messages[1], truncated_preview, error_hint]` (`<= 250` chars preview) so retries cannot overflow `num_ctx=4096`.
3. **[P2] Model Match Messaging & Local `.env`:**
   - [scripts/check_llm.py](scripts/check_llm.py): Added explicit `Exact model name match` output and clear `[INFO]` diagnostic when serving the local test GGUF while targeting `openai/gpt-oss-20b`. Created local gitignored `.env`.
4. **[P3] Streamlit `width="stretch"` Upgrade:**
   - Replaced all 13 `use_container_width=True` calls across [app.py](app.py), [ui/chat_page.py](ui/chat_page.py), [ui/conflict_map.py](ui/conflict_map.py), [ui/home.py](ui/home.py), [ui/ledger_page.py](ui/ledger_page.py), and [ui/upload_page.py](ui/upload_page.py) with `width="stretch"`, eliminating deprecation warnings.
5. **Regression Tests Added:**
   - [tests/test_resolution.py](tests/test_resolution.py): `test_unrelated_top_authority_conflict_ignored_when_synthesizer_cites_topic`
   - [tests/test_retrieval.py](tests/test_retrieval.py): `test_retriever_filters_low_scoring_off_topic_chunks`
   - [tests/test_llm.py](tests/test_llm.py): `test_llama_client_caps_retry_history_for_long_invalid_output`

---

## 5. Post-Fix Verification Results

1. **Automated Pytest Suite (`.venv\Scripts\python.exe -m pytest tests\ -v`):**
   - **54 passed in 30.58s** (`0` failures across all 9 test files).
2. **Exact Day 2 Task 5 Live E2E (`llama-server.exe` + `Qwen 2.5 1.5B`):**
   - **Test Case 1 (`"How many days of leave can employees carry forward?"`):** Retrieved only the 3 HR leave docs (`0.841`, `0.739`, `0.731`) -> **`RESOLVED`**, Primary Source **`HR_Policy_Revision_v2.txt`**, Final Answer **`"Employees can carry forward 12 leave days into the next calendar year."`**, Rejected/Flagged `HR_Policy_v1.txt:SUPERSEDED`, `HR_FAQ.txt:CONTRADICTED` (`108,810.02 ms`).
   - **Test Case 2 (`"What is the applicable travel allowance?"`):** Retrieved the 2 travel docs (`0.749`, `0.449`) -> **`UNRESOLVED`**, Reason Codes `['UNRESOLVED', 'CONTRADICTED']` (`99,163.79 ms`).
3. **Headless 6-Page Streamlit `AppTest` (Live `llama-server.exe`):**
   - Loaded 5 sample docs via sidebar button, ran Q1 (`RESOLVED`, `led_4150f9a3fa4f`, `96,620.6 ms`) and Q2 (`UNRESOLVED`, `led_cac6fe0d183b`, `66,740.3 ms`) with zero timeouts, verified 2 runs in Pages 4 & 5, verified `RESOLVED` / `UNRESOLVED` / `ALL` filters in Page 6, and observed zero deprecation warnings or exceptions.

---

## 6. Pending Work (Next Day)

1. Interactive Chrome DevTools / desktop browser verification of `http://localhost:8501` in a live Chrome session.
2. Live benchmark execution of `openai/gpt-oss-20b` (`scripts/run_evaluation.py --repeats 3`) on target hardware (>=16–24 GB VRAM or >=24–32 GB system RAM).
