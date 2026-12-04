# TruthGuard – Adversarial Verification for Multi-Agent Document Q&A

**Virtusa Jatayu Season 6 | Stage 2 Proof of Concept**

TruthGuard is a 100% local, zero-API-cost multi-agent document question-answering and verification system designed for **GPT-OSS 20B (`openai/gpt-oss-20b`)** served locally via **`llama.cpp`** (`llama-server.exe`). Instead of blindly summarizing retrieved passages when documents disagree, TruthGuard verifies claims adversarially, detects contradictions and outdated/superseded policies, applies deterministic precedence rules, and logs every decision in a **Conflict-Aware Evidence Ledger**.

---

## Why `llama.cpp` & GPT-OSS 20B?

- **Why `llama.cpp`:** Lightweight native C++ inference engine on Windows (zero Docker or Ollama daemon required), memory-mapped (`mmap`) GGUF loading, native support for the `gpt-oss` MXFP4 MoE architecture, and a built-in OpenAI-compatible HTTP endpoint (`/v1/chat/completions`, `/v1/models`, `/health`) with JSON-schema/JSON-object structured output.
- **Why `openai/gpt-oss-20b`:** Open-weight Apache 2.0 Mixture-of-Experts model (21B total / 3.6B active parameters) designed for strong local reasoning without external APIs or cloud costs (₹0).

---

## Key Features

- **Secure Document Ingestion (`src/ingestion/`, `src/utils/`):** Validates `.pdf` and `.txt` uploads (size limit, magic bytes, path-traversal protection), extracts text with PyMuPDF (`pymupdf`), cleans text, creates overlapping chunks, and extracts metadata (`doc_type`, `version`, `publication_date`, `effective_date`, `authority_level`, `applicability`, `supersedes`) into SQLite.
- **Hybrid Retrieval Agent (`src/retrieval/`):** Combines Sentence-Transformer embeddings (`all-MiniLM-L6-v2`) in ChromaDB with `BM25Okapi` keyword search and relative-score noise filtering (`>= 0.48 * best_score`).
- **Dual-Agent LLM Reasoning (`src/agents/`, `src/llm/`):**
  - Centralized `LlamaCppClient` (`src/llm/llama_client.py`) talking to `LLAMA_SERVER_URL` (`http://127.0.0.1:8080`) with zero API keys, Pydantic validation, JSON-schema -> `json_object` fallback, context-bounded retries, and `180s` CPU-safe default timeout.
  - **Synthesizer Agent:** Produces a preliminary answer and atomic claim-to-evidence mappings.
  - **Critic / Adversary Agent:** Audits claims (`SUPPORTED`, `CONTRADICTED`, `UNSUPPORTED`, `UNCERTAIN`), detects contradictions/staleness, and downgrades unbacked `SUPPORTED` claims.
- **Deterministic Resolution Engine (`src/verification/`):** Evaluates explicit supersession, applicability, authority hierarchy, dates, and verified/synthesized claims to output **`RESOLVED`** or **`UNRESOLVED`** (never assuming newest date = winner).
- **Conflict-Aware Evidence Ledger (`src/ledger/`):** SQLite audit trail storing questions, candidate/final answers, claims, supporting/rejected evidence, and reason codes (`SUPPORTED`, `SUPERSEDED`, `CONTRADICTED`, `UNSUPPORTED`, `UNRESOLVED`).
- **6-Page Streamlit UI (`app.py`, `ui/`):** Dashboard, Document Management, Ask TruthGuard, Evidence Viewer, Conflict Visualization, and Evidence Ledger.

---

## Hardware Requirements & Local Setup Notes

- **Target `openai/gpt-oss-20b` (`MXFP4` GGUF, ~11.3–12.1 GB):** Requires **16–24 GB VRAM** or **24–32 GB system RAM** for smooth, non-swapped inference with a `4096` context window.
- **Development Laptop Note (Inspected System):** `AMD Ryzen 7 5700U` (16 logical cores), `13.85 GB` usable RAM (`2.00 GB` shared by `AMD Radeon(TM) Graphics`), `1.18 GB` free on `C:`, `190.14 GB` free on `E:`.
  - Because `gpt-oss-20b` exceeds available physical RAM on a 13.85 GB machine, `llama.cpp` and models are stored strictly on **`E:`**, and a lightweight local test GGUF (`E:\PROJECTS\Models\Local-Test\qwen2.5-1.5b-instruct-q4_k_m.gguf`, ~1.07 GB) is used for fast local verification while keeping `openai/gpt-oss-20b` as the configured primary target for >=16–32 GB hosts.

---

## Quick Start (Windows PowerShell)

### 1. Python Environment
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
copy .env.example .env
```

> **Model Switching Profiles:** Keep `openai/gpt-oss-20b` as the primary configured target ([`.env.gpt-oss-20b.example`](.env.gpt-oss-20b.example)), or switch temporarily on low-RAM laptops using [`.env.local-qwen.example`](.env.local-qwen.example) (`TRUTHGUARD_LLM_PROFILE=local_test`). See full steps in [docs/model_switching.md](docs/model_switching.md).

### 2. Install `llama.cpp` & Model Outside Source Code (`E:\PROJECTS\`)
- `llama.cpp` Windows x64 binaries (`b12858`): `E:\PROJECTS\Tools\llama.cpp\llama-server.exe`
- Target `gpt-oss-20b` GGUF folder: `E:\PROJECTS\Models\GPT-OSS-20B\` (place `gpt-oss-20b-mxfp4.gguf` from `ggml-org/gpt-oss-20b-GGUF` here on a 16–32 GB host)
- Approved local-laptop test GGUF: `E:\PROJECTS\Models\Local-Test\qwen2.5-1.5b-instruct-q4_k_m.gguf`

### 3. Start the Local `llama.cpp` Inference Server
**With target GPT-OSS 20B (on >=16 GB VRAM / >=24–32 GB RAM host):**
```powershell
& "E:\PROJECTS\Tools\llama.cpp\llama-server.exe" `
  -m "E:\PROJECTS\Models\GPT-OSS-20B\gpt-oss-20b-mxfp4.gguf" `
  --alias "openai/gpt-oss-20b" `
  --host 127.0.0.1 --port 8080 --ctx-size 4096 --jinja
```

**With the lightweight local-laptop test GGUF (verified on 13.85 GB RAM):**
```powershell
& "E:\PROJECTS\Tools\llama.cpp\llama-server.exe" `
  -m "E:\PROJECTS\Models\Local-Test\qwen2.5-1.5b-instruct-q4_k_m.gguf" `
  --host 127.0.0.1 --port 8080 --ctx-size 4096 --threads 8 -ngl 0 --jinja
```

### 4. Verify Integration & Launch TruthGuard UI
In a second PowerShell terminal inside `E:\PROJECTS\Virtusa-Jatayu`:
```powershell
.venv\Scripts\python.exe scripts\check_llm.py
.venv\Scripts\python.exe scripts\test_live_llama.py
.venv\Scripts\streamlit.exe run app.py
```
Open `http://localhost:8501`, click **Load Demo HR Dataset** in the sidebar, and test both demo questions on **Ask TruthGuard**.

### 5. Run Automated Tests & Evaluation
```powershell
# Run all 66 unit, UI smoke, and end-to-end tests (mocked LLM)
.venv\Scripts\python.exe -m pytest tests\ -v

# Run evaluation benchmark against a running llama-server
.venv\Scripts\python.exe scripts\run_evaluation.py --repeats 1
```

---

## Development Logs

- [DAY_01_DEVELOPMENT_LOG.md](DAY_01_DEVELOPMENT_LOG.md) — Day 1 implementation, hardware audit, and `llama.cpp` migration.
- [DAY_02_DEVELOPMENT_LOG.md](DAY_02_DEVELOPMENT_LOG.md) — Day 2 codebase walkthrough verification, live E2E & 6-page Streamlit `AppTest`, and P0–P3 bug fixes.
