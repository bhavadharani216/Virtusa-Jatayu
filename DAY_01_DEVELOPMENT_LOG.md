# DAY 01 DEVELOPMENT LOG – TruthGuard

**Project:** TruthGuard – Adversarial Verification for Multi-Agent Document Q&A  
**Competition:** Virtusa Jatayu Season 6 (Stage 2 – Proof of Concept)  
**Development Day:** Day 01  
**Date:** 30 November 2026  
**Repository:** `E:\PROJECTS\Virtusa-Jatayu` (`https://github.com/bhavadharani216/Virtusa-Jatayu.git`)  

---

## 1. Project Introduction

### What Is TruthGuard?
**TruthGuard** is a local-first, multi-agent Artificial Intelligence (AI) system built in Python with a Streamlit web interface for answering questions over collections of enterprise or policy documents—especially when those documents disagree with one another.

### What Problem Does It Solve?
In real organizations, document folders rarely contain one clean, up-to-date truth. Instead, they hold:
- Old policy PDFs alongside newer policy revisions.
- Outdated Frequently Asked Questions (FAQs) that were never updated.
- Contradictory numbers, dates, or instructions across different departments.
- Documents with different applicability rules (for example, full-time vs. part-time staff) or missing metadata.

When a traditional document chatbot (a standard Retrieval-Augmented Generation, or **RAG**, chatbot) searches these files, it retrieves the top matching paragraphs and asks a single Large Language Model (LLM) to summarize an answer. If two files disagree, a normal chatbot frequently blends the conflicting numbers together or confidently picks one without telling the user *why*—or that a disagreement even existed.

### Why Document Contradiction Detection Matters
In compliance, Human Resources (HR), finance, legal, and operations workflows, giving a confident wrong answer is worse than saying *"we cannot be sure."* If Policy v1 says 10 leave days, an HR FAQ says 15 days, and Policy Revision v2 says 12 days while explicitly superseding v1, users need to know:
1. Which rule is currently valid (`12 leave days`).
2. Which older rule was replaced (`HR_Policy_v1.txt`, marked `SUPERSEDED`).
3. Which conflicting source is non-authoritative (`HR_FAQ.txt`, marked `CONTRADICTED`).
4. When two equal-authority policies conflict without either replacing the other—in which case the system must refuse to guess and mark the result **`UNRESOLVED`**.

### Main Objective and What Makes TruthGuard Different
TruthGuard's core rule is: **verify evidence before presenting an answer.** Instead of trusting a single LLM generation step, TruthGuard separates **retrieval**, **draft answering**, **adversarial critique**, **deterministic rule-based resolution**, and **persistent audit logging** into distinct components.

### Expected Users and Use Cases
- **Employees & Operations Teams:** Asking HR, leave, travel reimbursement, and remote-work policy questions with verifiable citations.
- **Compliance & Policy Reviewers:** Detecting outdated FAQs, conflicting department policies, and un-repealed overlapping rules across document repositories.
- **Competition Evaluators / Technical Reviewers:** Demonstrating auditable, conflict-aware multi-agent RAG for **Virtusa Jatayu Season 6**.

---

## 2. Today's Initial Project Inspection

Day 01 began with inspecting the repository (`E:\PROJECTS\Virtusa-Jatayu`), which started empty apart from its `.git` directory (`main` branch configured for `https://github.com/bhavadharani216/Virtusa-Jatayu.git`), and then building the complete 10-phase TruthGuard Proof of Concept (POC). Initially, the LLM layer was implemented for **Ollama**, followed by a full inspection and migration to **`llama.cpp`** as the local inference runtime.

Before replacing Ollama with `llama.cpp`, a repository-wide inspection mapped out the existing architecture and every Ollama reference:

- **Existing Folder Structure:**
  - `config/` (`settings.py`): Centralized paths, upload limits, chunking sizes, and retrieval weights.
  - `src/ingestion/` (`pdf_extractor.py`, `text_cleaner.py`, `chunker.py`, `metadata_manager.py`, `pipeline.py`): PyMuPDF PDF/TXT extraction, text cleaning, overlapping chunking, heuristic metadata extraction, and SQLite storage.
  - `src/retrieval/` (`embeddings.py`, `vector_store.py`, `keyword_search.py`, `retriever.py`): `all-MiniLM-L6-v2` embeddings in ChromaDB combined with `BM25Okapi` keyword search and relative-score noise filtering.
  - `src/llm/` (`model_config.py`, `ollama_client.py`, `output_parser.py`): Centralized config defaulting to `gpt-oss:20b` on `http://localhost:11434`, using the official `ollama` Python SDK (`ollama>=0.4.7`) and Pydantic JSON validation.
  - `src/agents/` (`prompts.py`, `synthesizer.py`, `critic.py`): Prompt-injection-delimited prompts (`<retrieved_evidence>`) for the Synthesizer and Adversarial Critic agents, both calling `llm_client.generate_structured(...)`.
  - `src/verification/` (`models.py`, `contradiction_detector.py`, `temporal_checker.py`, `supersession_checker.py`, `resolution_engine.py`): Deterministic Python checks for numerical/currency conflicts, date/version signals, explicit supersession links, authority hierarchy, applicability, and `RESOLVED`/`UNRESOLVED` verdicts.
  - `src/ledger/` (`ledger_models.py`, `ledger_service.py`): SQLite Conflict-Aware Evidence Ledger storing claims, source decisions, and reason codes (`SUPPORTED`, `SUPERSEDED`, `CONTRADICTED`, `UNSUPPORTED`, `UNRESOLVED`).
  - `src/answer/` (`answer_generator.py`): `TruthGuardService` orchestrating the full pipeline.
  - `src/evaluation/` (`evaluator.py`) & `scripts/` (`check_llm.py`, `create_sample_data.py`, `run_evaluation.py`): Labelled evaluation harness and synthetic HR/Travel sample generator.
  - `ui/` & `app.py`: 6-page Streamlit interface (Dashboard, Document Management, Ask TruthGuard, Evidence Viewer, Conflict Visualization, Evidence Ledger).
  - `docs/` & `README.md`: Architecture document (`TMP-AD-AD-5-002` template), 9 Mermaid data-flow diagrams, tech stack, evaluation report, and Jatayu pitch guide.
- **Previous Automated Tests:** 51 pytest tests existed across 9 test files, verifying all components using mocked `OllamaLLMClient` responses, offline deterministic topic embedders, and a stubbed Streamlit UI module.
- **Ollama References Identified:** Found in `requirements.txt`, `.env.example`, `src/llm/model_config.py`, `src/llm/ollama_client.py`, `src/llm/__init__.py`, `src/agents/synthesizer.py`, `src/agents/critic.py`, `src/answer/answer_generator.py`, `scripts/check_llm.py`, `scripts/run_evaluation.py`, `ui/state.py`, `ui/chat_page.py`, `app.py`, 6 test files, `README.md`, and all 5 files in `docs/`.

---

## 3. Hardware Analysis

Before installing runtimes or downloading any large model files, live hardware diagnostics were executed on the development machine via Python (`platform`, `os`, `psutil`, `shutil`, and `winreg`).

### Measured Development Machine Specifications

| Hardware / OS Metric | Measured Value |
|---|---|
| **Operating System** | `Windows-11-10.0.26200-SP0` (64-bit, `AMD64`) |
| **Processor (CPU)** | `AMD Ryzen 7 5700U with Radeon Graphics` (8 cores / 16 logical CPUs) |
| **Installed Physical RAM** | 16 GB physical installed |
| **Usable RAM (Windows)** | **13.85 GB** usable (`11.43 GB` in use / **2.42 GB free** at inspection time) |
| **GPU / Shared Memory** | `AMD Radeon(TM) Graphics` (integrated Vega 8) with `2,147,483,648` bytes (**2.00 GB**) hardware-reserved UMA memory |
| **CUDA GPU** | None (`torch.cuda.is_available() == False`) |
| **`C:` Drive Free Space** | **1.18 GB free** (critically low) |
| **`E:` Drive Free Space** | **190.14 GB free** |

### Estimated Requirements for GPT-OSS 20B vs. Measured Laptop Limits

> **Note:** The machine specs above are **directly measured**. The memory footprints below for `openai/gpt-oss-20b` are **estimated requirements** based on its published architecture and GGUF quantization properties.

- `openai/gpt-oss-20b` is a Mixture-of-Experts (MoE) model with ~21 billion total parameters (~3.6 billion active parameters per token), released natively in 4-bit **MXFP4** format.
- Even though only 3.6B parameters activate per token, MoE token routing can select any expert, so all ~21B parameters must remain addressable in memory.
- **Estimated GGUF file sizes & RAM needs:**
  - `MXFP4` / `Q4_K_M` GGUF file size: roughly **11.3 GB – 12.1 GB**.
  - Plus Key-Value (KV) context cache at `ctx-size 4096` and compute buffers: roughly **+1.5 GB – 2.0 GB** (~13–14 GB for `llama-server.exe` alone).
  - Plus Windows 11 OS + Streamlit + Python + ChromaDB + SentenceTransformer (`all-MiniLM-L6-v2`): roughly **~4–6 GB** additional system RAM.
  - **Estimated total RAM/VRAM required for smooth non-swapping inference:** **16–24 GB VRAM** or **24–32 GB system RAM**.

### Technical Conclusions from Hardware Inspection
1. **Why GPU Offloading Was Not Used:** The `AMD Radeon(TM) Graphics` Vega 8 iGPU has no dedicated high-bandwidth VRAM; its 2.00 GB UMA buffer comes from the same 16 GB DDR4 system RAM pool. Offloading layers to the iGPU would not increase available memory and could starve Windows display buffers. CPU-only execution (`-ngl 0`) was therefore chosen for this laptop.
2. **Why CPU Inference of GPT-OSS 20B Was Not Run Locally:** Although `llama.cpp` supports memory-mapped (`mmap`) file loading, an ~11.5+ GB GGUF file on a machine with `13.85 GB` total usable RAM (`2.42 GB` free at inspection, and only `1.18 GB` free on `C:` for system pagefile growth) would force heavy SSD paging on every generated token, causing multi-minute delays per call or out-of-memory failures.
3. **Why GPT-OSS 20B Was Not Downloaded to This Machine:** Per project discipline, we did not download an ~11.5+ GB model onto a laptop that cannot run it reliably. Instead, **`E:\PROJECTS\Models\GPT-OSS-20B\`** was prepared for target >=16–32 GB hardware, and **Option C** was approved: complete the `llama.cpp` backend integration for `openai/gpt-oss-20b` while testing live local inference on `E:` with a small 1.07 GB model (`Qwen 2.5 1.5B Instruct Q4_K_M`).

---

## 4. Technology Selection and Justification

| Technology | Purpose | Why We Selected It |
|---|---|---|
| **GPT-OSS 20B (`openai/gpt-oss-20b`)** | Primary LLM | Selected for the final TruthGuard system (Apache 2.0 open-weight reasoning model) |
| **`llama.cpp`** | Local LLM runtime | Runs compatible GGUF models locally without Ollama, Docker, or paid cloud APIs |
| **GGUF** | Model file format | Standard self-contained binary format for `llama.cpp` with `mmap` and quantization support |
| **Qwen 2.5 1.5B (`Q4_K_M`)** | Temporary testing model | Small (~1.07 GB) instruction-tuned GGUF enabling live end-to-end integration testing on 13.85 GB RAM |
| **Python (3.12)** | Backend & orchestration | Implements ingestion, hybrid retrieval, agent pipelines, rules, and ledger logic cleanly |
| **Streamlit** | Frontend UI | Rapidly delivers a clean 6-page interactive POC interface in pure Python |
| **ChromaDB** | Vector database | Embedded persistent vector store needing zero external server setup |
| **BM25 (`rank-bm25`)** | Keyword retrieval | Captures exact policy numbers (`10`, `12`, `$45`), versions (`v1`, `v2`), and titles |
| **SQLite (`sqlite3`)** | Evidence & metadata storage | Built into Python; reliable ACID transactions for metadata and the Evidence Ledger |
| **Pydantic (v2)** | Schema validation | Enforces strict JSON contracts across LLM outputs, agents, and verification reports |
| **HTTPX** | HTTP communication | Clean, timeout-aware Python HTTP client connecting TruthGuard to local `llama-server.exe` |

### Detailed Component Breakdown

1. **GPT-OSS 20B (`openai/gpt-oss-20b`)**
   - *What it is:* OpenAI's open-weight 20B-class Mixture-of-Experts language model.
   - *Purpose in TruthGuard:* Powers the Synthesizer Agent (drafting candidate answers and extracting claims) and Critic Agent (adversarial conflict/staleness audit) in the final deployment.
   - *Communication:* Served via `llama-server.exe` over HTTP (`POST /v1/chat/completions`).
   - *Advantages & Limitations:* Open-weight Apache 2.0 license with zero per-token API cost; requires >=16–24 GB VRAM or >=24–32 GB RAM for smooth local execution.

2. **`llama.cpp` (`b12858`, Windows x64 CPU build)**
   - *What it is:* An open-source C/C++ inference engine (runtime) for executing GGUF language models locally. **Note:** `llama.cpp` is the inference runtime, *not* the language model itself.
   - *Purpose in TruthGuard:* Replaces Ollama by running GGUF models via `llama-server.exe` and exposing a local OpenAI-compatible HTTP endpoint.
   - *Communication:* Listens on `http://127.0.0.1:8080` and receives JSON payloads from `LlamaCppClient` (`httpx`).
   - *Advantages & Limitations:* Portable single-folder binary (`24.24 MB` archive), zero background daemon, supports `mmap` and `response_format` JSON grammars; CPU-only mode is slower than discrete GPU inference.

3. **GGUF (GPT-Generated Unified Format)**
   - *What it is:* A binary model storage format packing weights, tokenizer vocabulary, and chat metadata into one `.gguf` file.
   - *Purpose in TruthGuard:* Allows `llama.cpp` to memory-map and load quantized models directly from `E:\PROJECTS\Models\`.
   - *Advantages & Limitations:* Single-file portability and quantization flexibility; requires matching `llama.cpp` architecture support (verified in build `b12858`).

4. **Qwen 2.5 1.5B Instruct (`qwen2.5-1.5b-instruct-q4_k_m.gguf`)**
   - *What it is:* A compact 1.5-billion-parameter instruction-tuned model quantized to 4-bit `Q4_K_M` (~1.07 GB).
   - *Purpose in TruthGuard:* Temporary development/testing model approved under Option C to verify live `llama-server` HTTP connectivity, structured JSON parsing, and end-to-end TruthGuard flows on this 13.85 GB laptop.
   - *Advantages & Limitations:* Fits inside ~2.4 GB free RAM without SSD thrashing; smaller 1.5B reasoning depth makes occasional prose/schema mistakes compared to a 20B model, making TruthGuard's deterministic checks especially visible.

5. **Python 3.12**
   - *What it is:* General-purpose programming language.
   - *Purpose & Selection:* Hosts the entire backend (`src/`), Streamlit UI (`ui/`), scripts (`scripts/`), and pytest suite (`tests/`). Well-suited for AI/NLP prototypes without managing multi-language microservices.

6. **Streamlit (+ Plotly & Pandas)**
   - *What it is:* Python web app framework for data and AI interfaces.
   - *Purpose & Selection:* Renders the 6-page TruthGuard UI (Dashboard, Document Management, Ask TruthGuard, Evidence Viewer, Conflict Visualization, Evidence Ledger) directly from Python `TruthGuardService` calls. Ideal for POC demos; multi-tenant enterprise scaling in Stage 3 could swap the UI layer for FastAPI + React without rewriting `src/`.

7. **ChromaDB (+ Sentence Transformers `all-MiniLM-L6-v2`)**
   - *What it is:* An embedded vector database storing 384-dimensional text embeddings on disk (`data/chroma_db/`).
   - *Purpose & Selection:* Enables semantic search (finding passages by meaning even when exact wording differs) with zero external server setup. Requires Windows file-handle care during temporary directory cleanup.

8. **BM25 (`rank-bm25`)**
   - *What it is:* A classical lexical ranking algorithm (`BM25Okapi`).
   - *Purpose & Selection:* Complements ChromaDB by matching exact numbers (`10`, `12`, `$60`), version labels (`v1`, `v2`), and policy titles. Rebuilt in memory from SQLite chunks, which suits POC-scale corpora.

9. **SQLite (`sqlite3`)**
   - *What it is:* Python's built-in serverless relational database engine.
   - *Purpose & Selection:* Stores document metadata, cleaned text, chunks, and the Conflict-Aware Evidence Ledger (`data/truthguard.db`) with atomic transactions and foreign-key integrity. Designed for single-node POC concurrency.

10. **Pydantic (v2)**
    - *What it is:* Python data-validation library using type annotations.
    - *Purpose & Selection:* Validates `.env` settings, chunk schemas, Synthesizer outputs, Critic verification reports, and Ledger records—catching malformed LLM JSON before downstream rules run.

11. **HTTPX**
    - *What it is:* Modern synchronous/asynchronous Python HTTP client.
    - *Purpose & Selection:* Sends local `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` requests to `llama-server.exe` with explicit timeouts and zero API keys.

---

## 5. Why We Replaced Ollama with `llama.cpp`

It is important to keep the roles distinct:
- **`openai/gpt-oss-20b`** is the **Large Language Model (LLM)**—the trained neural network weights that generate text and reasoning.
- **`llama.cpp`** is the **inference runtime**—the software engine that loads a GGUF model file into memory and computes predictions.

### Ollama vs. `llama.cpp`

| Aspect | Previous Setup (`Ollama`) | Current Setup (`llama.cpp`) |
|---|---|---|
| **Architecture** | Background system service/daemon (`ollama serve`) + custom model registry (`blobs`) + `ollama` Python SDK | Standalone portable binary (`llama-server.exe`) loading `.gguf` files directly from any folder on `E:` |
| **Installation Footprint** | Requires Windows installer + system daemon + `OLLAMA_MODELS` env setup | 24.24 MB zip extracted directly to `E:\PROJECTS\Tools\llama.cpp\` |
| **API Interface** | Ollama-specific `/api/chat` via `ollama` pip package | Standard OpenAI-compatible local HTTP (`/v1/chat/completions`, `/v1/models`, `/health`) via `httpx` |
| **Model Control** | Abstracted behind Modelfiles | Explicit CLI control over `--ctx-size`, `--threads`, `-ngl`, `--jinja`, and `--alias` |
| **External API / Cost** | Local, free | Local, ₹0, zero external APIs, zero API keys |

### Why `llama.cpp` Fits TruthGuard Better Here
1. **Direct Local GGUF Control on `E:`:** No risk of model blobs accidentally filling the nearly-full `C:` drive (`1.18 GB` free).
2. **Standard OpenAI-Compatible Local HTTP:** Removing the `ollama` Python SDK lets `LlamaCppClient` talk over plain local HTTP (`httpx`) to `/v1/chat/completions` with `response_format` JSON constraints, making the client easily portable to any OpenAI-compatible local engine later.
3. **Zero Extra Daemons or Paid Services:** Runs strictly on the local machine when needed, using explicit thread and context settings tailored to laptop limits.

---

## 6. GPT-OSS 20B and Temporary Testing Model

### Primary Selected Model (Production / Target)
- **Name:** GPT-OSS 20B
- **Model Identifier:** `openai/gpt-oss-20b`
- **Target Directory:** `E:\PROJECTS\Models\GPT-OSS-20B\` (created and ready for `gpt-oss-20b-mxfp4.gguf`)
- **Purpose:** Final primary LLM configured as `DEFAULT_PRIMARY_MODEL` in `src/llm/model_config.py` and `.env.example`.
- **Current Status:** Selected and configured in TruthGuard, **but live inference has not yet been tested on this laptop** due to the 13.85 GB RAM hardware constraint.

### Temporary Development & Testing Model (Approved Option C)
- **Name:** Qwen 2.5 1.5B Instruct
- **Quantization:** `Q4_K_M`
- **File:** `qwen2.5-1.5b-instruct-q4_k_m.gguf`
- **Location:** `E:\PROJECTS\Models\Local-Test\`
- **Verified Size:** `1,065.56 MB` (~1.04–1.07 GB)
- **Purpose:** Strictly for live local `llama-server` integration, HTTP endpoint validation, structured JSON verification, and end-to-end pipeline testing on this hardware—**not** a permanent replacement for `openai/gpt-oss-20b`.

### Key Concepts in Simple English
- **What GGUF Means:** GGUF is a single-file format containing a model's numerical weights, vocabulary, and prompt template metadata so `llama.cpp` can open it directly without extra config files.
- **What Quantization Means (`Q4_K_M`, `MXFP4`):** Models are normally trained using 16-bit or 32-bit decimal numbers per weight. Quantization compresses those numbers into compact 4-bit integers (`Q4_K_M` or `MXFP4`), shrinking memory usage by ~3x–4x while preserving most reasoning quality.
- **How a Model Loads into Memory:** When `llama-server.exe` starts, it maps the `.gguf` weights into RAM (via `mmap`), allocates a **KV cache** sized to `--ctx-size` (`4096` tokens) to remember the conversation/prompt, and listens on `127.0.0.1:8080`.
- **How Responses Are Generated:** When `LlamaCppClient` sends a `POST /v1/chat/completions` JSON request, `llama-server` formats the messages using `--jinja`, runs the neural network token-by-token on CPU threads (`--threads 8`), constrains output tokens to valid JSON when requested, and returns the completed JSON response.

---

## 7. Today's Implementation Workflow (Chronological)

1. **Inspected the Existing Project:** Mapped the entire repository structure, agents, retrieval, deterministic resolution engine, ledger, UI, tests, and documentation.
2. **Identified All Ollama Dependencies and References:** Searched every project file for `ollama`, `11434`, and `gpt-oss` references (173 lines across code, config, scripts, UI, tests, and docs).
3. **Checked Live Hardware Specifications:** Measured Windows 11 OS, `AMD Ryzen 7 5700U`, `13.85 GB` usable RAM (`2.42 GB` free), `AMD Radeon(TM) Graphics` (`2.00 GB` shared UMA), `C:` (`1.18 GB` free), and `E:` (`190.14 GB` free).
4. **Evaluated GPT-OSS 20B Compatibility:** Analyzed MoE `MXFP4` / `Q4_K_M` (~11.3–12.1 GB) + KV cache (~1.5–2.0 GB) + OS/Python overhead and identified the local RAM/swap bottleneck.
5. **Selected Option C:** Preserved `openai/gpt-oss-20b` as the primary model in code/config while approving a small local-test GGUF for live laptop verification.
6. **Downloaded and Extracted `llama.cpp`:** Fetched official GitHub release `b12858` (`llama-b12858-bin-win-cpu-x64.zip`, `24.24 MB`) and extracted 52 files to `E:\PROJECTS\Tools\llama.cpp\`.
7. **Verified `llama-server.exe` Installation:** Executed `llama-server.exe --version` (`1.1.0-dev build 12858`) and `--help` to confirm Windows x64 CPU flags (`--ctx-size`, `--threads`, `-ngl`, `--moe-cache-cpu-share`).
8. **Inspected Compatible Qwen GGUF Files:** Queried Hugging Face (`Qwen/Qwen2.5-1.5B-Instruct-GGUF`) to verify available quantizations and exact filename.
9. **Downloaded Local-Test GGUF to `E:`:** Streamed `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`1,065.56 MB`) to `E:\PROJECTS\Models\Local-Test\` and verified its `b'GGUF'` magic header; created `E:\PROJECTS\Models\GPT-OSS-20B\`.
10. **Updated Environment Configuration:** Updated `.env.example` to `TRUTHGUARD_LLM_MODEL=openai/gpt-oss-20b`, `LLAMA_SERVER_URL=http://127.0.0.1:8080`, `TRUTHGUARD_LLM_MAX_TOKENS=1024`, removing `OLLAMA_BASE_URL` and `OLLAMA_MODELS` notes.
11. **Updated Python Dependencies:** Replaced `ollama>=0.4.7` with `httpx>=0.27.0` in `requirements.txt`.
12. **Created `src/llm/llama_client.py`:** Built `LlamaCppClient` using `httpx.Client` against `/health`, `/v1/models`, and `/v1/chat/completions`, supporting `json_schema` with automatic `json_object` fallback (excluding `exceed_context_size_error`) and structured retry/error classes.
13. **Updated Centralized Model Configuration:** Updated `src/llm/model_config.py` (`DEFAULT_PRIMARY_MODEL = "openai/gpt-oss-20b"`, `DEFAULT_LLAMA_SERVER_URL = "http://127.0.0.1:8080"`, `max_tokens`, and `validate_default=True` URL normalization) and exported `LlamaCppClient` in `src/llm/__init__.py`.
14. **Updated Synthesizer and Critic Agents:** Switched type hints and defaults in `src/agents/synthesizer.py` and `src/agents/critic.py` from `OllamaLLMClient` to `LlamaCppClient`.
15. **Updated Answer Orchestration:** Switched `TruthGuardService` in `src/answer/answer_generator.py` to accept/instantiate `LlamaCppClient`.
16. **Updated Streamlit UI Integration:** Replaced `check_ollama_status` with `check_llm_status` in `ui/state.py`, updated sidebar status in `app.py`, and updated error hints in `ui/chat_page.py`.
17. **Updated Health-Check & Evaluation Scripts:** Updated `scripts/check_llm.py` and `scripts/run_evaluation.py` for `llama-server.exe`.
18. **Removed Ollama Implementation and Package:** Deleted `src/llm/ollama_client.py` and ran `pip uninstall -y ollama` inside `.venv`.
19. **Updated Automated Tests:** Migrated `tests/test_llm.py`, `tests/test_synthesizer.py`, `tests/test_critic.py`, `tests/test_ledger.py`, `tests/test_ui_smoke.py`, and `tests/test_end_to_end.py` to mock `httpx.Client` / `LlamaCppClient`.
20. **Created Live Inference Integration Script:** Added `scripts/test_live_llama.py` to test live server health, basic generation, indexing, HR Leave (`RESOLVED`), Travel Meal (`UNRESOLVED`), and SQLite Ledger persistence in an isolated temp directory.
21. **Started `llama-server.exe` with Qwen 2.5 1.5B:** Discovered during the first live run that the Critic prompt uses `2,357` tokens (`> 2048`), so restarted `llama-server.exe` with `--ctx-size 4096`.
22. **Tested Local Endpoint & Basic Prompt:** `scripts/check_llm.py` confirmed HTTP connectivity and validated `HealthCheckReply` JSON; `generate_text()` returned `'READY'`.
23. **Tested Structured JSON Generation:** Confirmed Pydantic validation and automatic `json_schema` -> `json_object` fallback on `llama-server`.
24. **Tested Synthesizer and Critic Agents Live:** Both agents executed against the live model on CPU.
25. **Tested Complete TruthGuard Workflows Live:** Both the HR Leave (`RESOLVED`, 12 days) and Travel Meal (`UNRESOLVED`, $60 vs $45) cases passed and saved to SQLite (`LIVE INTEGRATION PASS: True`).
26. **Updated Project Documentation:** Updated `README.md`, `docs/architecture.md`, `docs/data_flow.md`, `docs/technical_stack.md`, `docs/model_evaluation.md`, and `docs/presentation_and_demo_guide.md` for `llama.cpp`.
27. **Verified Zero Remaining Ollama Dependencies:** Scanned the entire repository—only 2 descriptive prose mentions remain (noting *no Ollama daemon needed*).
28. **Executed Final Automated Test Suite:** Ran `.venv\Scripts\python.exe -m pytest tests\ -v` -> **51 passed in 24.39s**.

---

## 8. Updated Project Architecture

TruthGuard preserves its full 10-stage verification pipeline:

1. **Document Ingestion (`file_validation.py`, `pipeline.py`):** Validates `.pdf`/`.txt` extensions, 20 MB limit, safe filenames, magic bytes, and content hashes.
2. **Document Extraction (`pdf_extractor.py`):** Extracts text page-by-page using PyMuPDF (`pymupdf`) or decodes plain text safely.
3. **Text Cleaning & Chunking (`text_cleaner.py`, `chunker.py`, `metadata_manager.py`):** Normalizes text, splits into overlapping 500-char chunks, extracts explicit metadata (`version`, `publication_date`, `effective_date`, `authority_level`, `applicability`, `supersedes`), and persists to SQLite.
4. **Hybrid Retrieval (`embeddings.py`, `vector_store.py`, `keyword_search.py`):** Indexes embeddings (`all-MiniLM-L6-v2`) in ChromaDB and builds a `BM25Okapi` keyword index.
5. **Retriever Agent (`retriever.py`):** Fuses semantic (`0.6`) and normalized keyword (`0.4`) scores, filters off-topic noise (`>= 0.35 * best_score`), and enriches passages with live SQLite metadata.
6. **Synthesizer Agent (`synthesizer.py`):** Calls `LlamaCppClient` (`openai/gpt-oss-20b` via `llama.cpp`) with `<retrieved_evidence>` delimiters to draft a candidate answer and extract atomic claims while stripping fabricated citations.
7. **Critic / Adversary Agent (`critic.py`):** Runs deterministic pre-checks (numeric/currency conflicts, explicit supersessions, temporal signals) + an adversarial LLM audit (`LlamaCppClient`) to classify claims (`SUPPORTED`, `CONTRADICTED`, `UNSUPPORTED`, `UNCERTAIN`) and downgrade any `SUPPORTED` claim lacking verified evidence.
8. **Rule-Based Resolution Engine (`resolution_engine.py`):** Uses **deterministic Python rules**—not LLM guesswork—to evaluate supersession, applicability, source authority (`authoritative_policy > memo_guidance > informational_faq > unknown > draft`), dates, and supported claims, returning **`RESOLVED`** or **`UNRESOLVED`**.
9. **Conflict-Aware Evidence Ledger (`ledger_service.py`):** Persists the question, answers, claims, source decisions, and reason codes (`SUPPORTED`, `SUPERSEDED`, `CONTRADICTED`, `UNSUPPORTED`, `UNRESOLVED`) in SQLite.
10. **Final Answer Generation & UI (`answer_generator.py`, `ui/`):** Returns the verified answer with citations, rejected/conflicting sources, and audit trace to the 6-page Streamlit interface.

### Why Deterministic Rules Decide Final Conflict Resolution
Even strong LLMs can be swayed by recency bias (assuming a February 2025 FAQ overrides a January 2025 Policy) or hallucinate precedence. By keeping the LLM strictly responsible for *reading, claim extraction, and adversarial critique* while putting final precedence into **deterministic Python rules**, TruthGuard guarantees repeatable, explainable, auditable verdicts.

### System Architecture Diagram

```mermaid
flowchart LR
    U["User"] --> UI["Streamlit UI (6 Pages)"]
    UI --> Svc["TruthGuardService"]
    Svc --> R["1. Retriever Agent (ChromaDB + BM25)"]
    R --> S["2. Synthesizer Agent (LlamaCppClient)"]
    S --> C["3. Critic / Adversary Agent (LlamaCppClient)"]
    R --> C
    C --> Res["4. Rule-Based Resolution Engine"]
    Res --> Led[("5. Conflict-Aware Evidence Ledger (SQLite)")]
    Res --> UI
    S -.->|"HTTP /v1/chat/completions"| LS["llama.cpp Server (llama-server.exe)"]
    C -.->|"HTTP /v1/chat/completions"| LS
```

### Question-Answering Data Flow Diagram

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant Svc as TruthGuardService
    participant Ret as RetrieverAgent
    participant Syn as SynthesizerAgent
    participant Cri as CriticAgent
    participant LLM as llama-server.exe (GGUF)
    participant Res as ResolutionEngine
    participant Led as LedgerService (SQLite)

    User->>UI: Submit question
    UI->>Svc: ask(question, user_applicability)
    Svc->>Ret: retrieve(question)
    Ret-->>Svc: Ranked RetrievedEvidence + Metadata
    Svc->>Syn: synthesize(question, evidence)
    Syn->>LLM: POST /v1/chat/completions (json_schema / json_object)
    LLM-->>Syn: JSON Candidate Answer + Claims
    Syn-->>Svc: Validated SynthesizerOutput
    Svc->>Cri: verify(question, candidate, evidence)
    Cri->>LLM: POST /v1/chat/completions (adversarial prompt)
    LLM-->>Cri: JSON Claim Statuses + Critique
    Cri-->>Svc: VerificationReport (with unbacked-claim guardrail)
    Svc->>Res: resolve(question, evidence, candidate, report)
    Res-->>Svc: ResolutionResult (RESOLVED or UNRESOLVED)
    Svc->>Led: record_verification(...)
    Led-->>Svc: Saved LedgerEntry
    Svc-->>UI: Verified Answer or Conflict Warning
```

---

## 9. How the Model Works in TruthGuard (Step-by-Step)

1. A user types a question into the **Ask TruthGuard** page in Streamlit (`app.py` / `ui/chat_page.py`).
2. `TruthGuardService.ask()` in `src/answer/answer_generator.py` coordinates the pipeline.
3. `RetrieverAgent` embeds the question with `all-MiniLM-L6-v2`, queries ChromaDB + BM25, and returns the highest-scoring passages with document versions, dates, authority levels, and supersession tags.
4. `SynthesizerAgent` wraps those passages in sanitized `<retrieved_evidence>` XML delimiters and asks `LlamaCppClient` for a structured candidate answer and claim list.
5. `LlamaCppClient` sends a standard local HTTP `POST` request to `http://127.0.0.1:8080/v1/chat/completions` using `httpx` (with zero API keys).
6. `llama-server.exe` runs the loaded GGUF model on the configured CPU threads and returns a JSON completion object (`choices[0].message.content`).
7. `output_parser.py` extracts the JSON (even if wrapped in markdown fences) and validates it against Pydantic models, retrying up to `max_retries` if invalid.
8. `CriticAgent` runs deterministic numeric/supersession/temporal checks, sends the candidate answer + evidence + deterministic pre-checks to `LlamaCppClient`, validates the Critic's JSON report, strips fabricated citations, and downgrades any unbacked `SUPPORTED` claim to `UNSUPPORTED`.
9. `ResolutionEngine` applies deterministic Python rules over authority, explicit supersession, applicability, and verified claims to return `RESOLVED` or `UNRESOLVED`.
10. `LedgerService` saves the complete verification trace into SQLite (`evidence_ledger` and `ledger_source_decisions`).
11. Streamlit displays the final verified answer (or unresolved conflict warning), primary source metadata, claim statuses, and ledger audit details.

---

## 10. Features and Improvements Completed Today

| Feature / Improvement | Purpose | Benefit to TruthGuard |
|---|---|---|
| **Local Inference via `llama.cpp`** | Run GGUF models using `llama-server.exe` | Zero external APIs, ₹0 cost, full local data privacy |
| **OpenAI-Compatible Local HTTP** | Communicate over `/health`, `/v1/models`, `/v1/chat/completions` | Clean, portable standard interface using `httpx` |
| **Centralized `LLMConfig`** | Single config in `src/llm/model_config.py` + `.env` | Easy switching between `openai/gpt-oss-20b` and test GGUFs |
| **Structured JSON + Fallback** | Requests `json_schema`, falls back to `json_object` on HTTP 4xx | Works reliably across both small test GGUFs and full models |
| **Pydantic Validation & Retries** | Validates every LLM payload via `parse_structured_response` | Prevents malformed JSON from breaking downstream agents |
| **Timeout & Connection Errors** | Typed `LLMTimeoutError`, `LLMConnectionError`, `LLMModelNotFoundError` | Graceful UI error messages if server is offline or busy |
| **Context-Limit Safeguard** | Avoids `json_object` fallback on `exceed_context_size_error` | Surfaces clear `--ctx-size` errors instead of misleading retries |
| **Synthesizer & Critic Agents** | Separate dual-agent prompts over `LlamaCppClient` | Isolates drafting from adversarial fact/conflict checking |
| **Deterministic Resolution Engine** | Pure Python precedence & `UNRESOLVED` safety rules | Overrides weak LLM guesses when equal-authority docs conflict |
| **Evidence Ledger Integration** | SQLite audit trail with 5 standard reason codes | Full traceability for demos and compliance inspection |
| **Updated Streamlit Sidebar** | Shows `llama.cpp` status, configured model, and loaded GGUF | Immediate visual feedback before running queries |
| **Live Verification Scripts** | `scripts/check_llm.py` and `scripts/test_live_llama.py` | One-command proof of live `llama-server` health and QA flows |
| **Ollama Removal** | Uninstalled `ollama` SDK and deleted `ollama_client.py` | Zero unused daemon dependencies or dead code |

---

## 11. Live Testing Results

### `llama.cpp` & Model Runtime Setup
- **Binary:** `E:\PROJECTS\Tools\llama.cpp\llama-server.exe` (`version: 1.1.0-dev, build 12858`)
- **Loaded Model:** `E:\PROJECTS\Models\Local-Test\qwen2.5-1.5b-instruct-q4_k_m.gguf` (`1,065.56 MB`)
- **Server Settings Used:** `--host 127.0.0.1 --port 8080 --ctx-size 4096 --threads 8 -ngl 0 --jinja`

### Live Integration Test Results (`scripts/check_llm.py` & `scripts/test_live_llama.py`)

| Check / Test Case | Observed Live Outcome |
|---|---|
| **Server Health & Models** | `reachable: True`, loaded `qwen2.5-1.5b-instruct-q4_k_m.gguf` |
| **Structured JSON Check** | `HealthCheckReply` validated (`{"status": "OK", "ready": true}`) |
| **Basic Text Prompt** | Returned `'READY'` |
| **Document Ingestion & Indexing** | Loaded & indexed 5 synthetic HR/Travel documents into SQLite + ChromaDB + BM25 |
| **Query 1: Leave Carry-Forward** (*"How many leave days can I carry forward?"*) | **Status:** `RESOLVED` \| **Answer:** *"Employees can carry forward 12 leave days into the next calendar year."* \| **Primary Source:** `HR_Policy_Revision_v2.txt` \| **Rejected/Flagged:** `HR_Policy_v1.txt:SUPERSEDED`, `HR_FAQ.txt:CONTRADICTED` \| **Observed Time:** `70,274.94 ms` (**~70.27 seconds**) |
| **Query 2: Domestic Travel Meal Cap** (*"What is the domestic business travel meal allowance?"*) | **Status:** `UNRESOLVED` \| **Conflicts:** `True` \| **Reason Codes:** `['UNRESOLVED', 'CONTRADICTED']` (deterministic conflict check caught `$60` vs `$45` even though the 1.5B Synthesizer guessed `$60 per day`) \| **Observed Time:** `37,082.64 ms` (**~37.08 seconds**) |
| **Evidence Ledger Persistence** | Saved 2 verification records to temporary SQLite DB (`LIVE INTEGRATION PASS: True`) |

> **Important Note on Execution Times:** The ~70.27s and ~37.08s timings are single-run observations on this specific laptop (`AMD Ryzen 7 5700U` CPU-only, `-ngl 0`, `--ctx-size 4096`) with the 1.5B test model and include initial embedding model loading; they are **not** guaranteed performance benchmarks or `gpt-oss-20b` speeds.

### Automated Pytest Suite (Mocked LLM + Offline Embedder)
- **Command:** `.venv\Scripts\python.exe -m pytest tests\ -v`
- **Result:** **51 passed in 24.39s** (0 failures across all 9 test files: `test_llm.py`, `test_ingestion.py`, `test_retrieval.py`, `test_synthesizer.py`, `test_critic.py`, `test_resolution.py`, `test_ledger.py`, `test_ui_smoke.py`, and `test_end_to_end.py`).
- **Distinction:** These 51 tests use mocked `httpx.Client` responses, offline topic embedders, and a stubbed Streamlit module to deterministically verify business logic and error paths, whereas `scripts/check_llm.py` and `scripts/test_live_llama.py` ran live inference against `llama-server.exe`.

---

## 12. File-Level Changes

### LLM Implementation
- **Created:** [`src/llm/llama_client.py`](file:///e:/PROJECTS/Virtusa-Jatayu/src/llm/llama_client.py) — `LlamaCppClient` HTTP wrapper and custom `LLMError` hierarchy.
- **Modified:** [`src/llm/model_config.py`](file:///e:/PROJECTS/Virtusa-Jatayu/src/llm/model_config.py) — centralized `openai/gpt-oss-20b` and `http://127.0.0.1:8080` settings.
- **Modified:** [`src/llm/__init__.py`](file:///e:/PROJECTS/Virtusa-Jatayu/src/llm/__init__.py) — exports `LlamaCppClient` and `DEFAULT_LLAMA_SERVER_URL`.
- **Removed:** `src/llm/ollama_client.py` (replaced by `llama_client.py`).

### Agents & Orchestration
- **Modified:** [`src/agents/synthesizer.py`](file:///e:/PROJECTS/Virtusa-Jatayu/src/agents/synthesizer.py) and [`src/agents/critic.py`](file:///e:/PROJECTS/Virtusa-Jatayu/src/agents/critic.py) — updated client type hints/defaults to `LlamaCppClient`.
- **Modified:** [`src/answer/answer_generator.py`](file:///e:/PROJECTS/Virtusa-Jatayu/src/answer/answer_generator.py) — updated `TruthGuardService` to instantiate `LlamaCppClient`.

### Scripts
- **Created:** [`scripts/test_live_llama.py`](file:///e:/PROJECTS/Virtusa-Jatayu/scripts/test_live_llama.py) — live end-to-end integration test against running `llama-server.exe`.
- **Modified:** [`scripts/check_llm.py`](file:///e:/PROJECTS/Virtusa-Jatayu/scripts/check_llm.py) and [`scripts/run_evaluation.py`](file:///e:/PROJECTS/Virtusa-Jatayu/scripts/run_evaluation.py) — updated health check and benchmark messages for `llama.cpp`.

### UI
- **Modified:** [`ui/state.py`](file:///e:/PROJECTS/Virtusa-Jatayu/ui/state.py), [`ui/chat_page.py`](file:///e:/PROJECTS/Virtusa-Jatayu/ui/chat_page.py), and [`app.py`](file:///e:/PROJECTS/Virtusa-Jatayu/app.py) — replaced Ollama checks/messages with `check_llm_status()` and `llama.cpp` server status.

### Tests
- **Modified:** [`tests/test_llm.py`](file:///e:/PROJECTS/Virtusa-Jatayu/tests/test_llm.py), [`tests/test_synthesizer.py`](file:///e:/PROJECTS/Virtusa-Jatayu/tests/test_synthesizer.py), [`tests/test_critic.py`](file:///e:/PROJECTS/Virtusa-Jatayu/tests/test_critic.py), [`tests/test_ledger.py`](file:///e:/PROJECTS/Virtusa-Jatayu/tests/test_ledger.py), [`tests/test_ui_smoke.py`](file:///e:/PROJECTS/Virtusa-Jatayu/tests/test_ui_smoke.py), and [`tests/test_end_to_end.py`](file:///e:/PROJECTS/Virtusa-Jatayu/tests/test_end_to_end.py) — migrated mocks from `ollama` to `httpx.Client` / `LlamaCppClient`.

### Configuration & Dependencies
- **Modified:** [`.env.example`](file:///e:/PROJECTS/Virtusa-Jatayu/.env.example) and [`requirements.txt`](file:///e:/PROJECTS/Virtusa-Jatayu/requirements.txt) — removed `ollama`, added `httpx>=0.27.0` and `LLAMA_SERVER_URL`.

### Documentation
- **Modified:** [`README.md`](file:///e:/PROJECTS/Virtusa-Jatayu/README.md), [`docs/architecture.md`](file:///e:/PROJECTS/Virtusa-Jatayu/docs/architecture.md), [`docs/data_flow.md`](file:///e:/PROJECTS/Virtusa-Jatayu/docs/data_flow.md), [`docs/technical_stack.md`](file:///e:/PROJECTS/Virtusa-Jatayu/docs/technical_stack.md), [`docs/model_evaluation.md`](file:///e:/PROJECTS/Virtusa-Jatayu/docs/model_evaluation.md), and [`docs/presentation_and_demo_guide.md`](file:///e:/PROJECTS/Virtusa-Jatayu/docs/presentation_and_demo_guide.md) — replaced Ollama instructions with verified `llama.cpp` + `gpt-oss-20b` setup and Option C test findings.

---

## 13. How to Run TruthGuard (Verified Commands)

### Terminal 1 – Start the Local `llama-server`
Run this command in **PowerShell Terminal 1** and leave it running:

```powershell
& "E:\PROJECTS\Tools\llama.cpp\llama-server.exe" `
  -m "E:\PROJECTS\Models\Local-Test\qwen2.5-1.5b-instruct-q4_k_m.gguf" `
  --host 127.0.0.1 `
  --port 8080 `
  --ctx-size 4096 `
  --threads 8 `
  -ngl 0 `
  --jinja
```
*(Wait until the console shows the HTTP server listening on `127.0.0.1:8080`. Note: `--ctx-size 4096` is required because the Critic verification prompt uses over 2,048 tokens.)*

### Terminal 2 – Verify Connectivity, Run Tests, and Launch Streamlit
Open a **second PowerShell terminal** inside `E:\PROJECTS\Virtusa-Jatayu`:

```powershell
# 1. Check local llama-server connectivity and structured JSON response
.venv\Scripts\python.exe scripts\check_llm.py

# 2. Run live end-to-end integration test (uses isolated temp DB)
.venv\Scripts\python.exe scripts\test_live_llama.py

# 3. Run full automated unit & scenario test suite (51 mocked/offline tests)
.venv\Scripts\python.exe -m pytest tests\ -v

# 4. Launch the 6-page Streamlit web application
.venv\Scripts\streamlit.exe run app.py
```

---

## 14. Limitations and Pending Work

1. **GPT-OSS 20B Not Yet Loaded or Tested Locally:** `openai/gpt-oss-20b` has not been downloaded or run on this 13.85 GB usable-RAM laptop because its ~11.3–12.1 GB weights plus context overhead exceed available physical RAM.
2. **Live Integration Validated with Temporary 1.5B Model:** Today's live end-to-end checks used `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`1,065.56 MB`). While it verified HTTP communication, JSON parsing, deterministic rules, and ledger storage, a 1.5B model has weaker reasoning than `gpt-oss-20b`.
3. **Target Hardware Requirement:** Running `openai/gpt-oss-20b` reliably requires a machine with **16–24 GB VRAM** or **24–32 GB system RAM** (or hosting `llama-server.exe` on a teammate/lab workstation and pointing `LLAMA_SERVER_URL` to it).
4. **Pending Benchmarks & Comparisons:** Running `scripts/run_evaluation.py` against `openai/gpt-oss-20b` to record real accuracy, P95/P99 latency, and consistency metrics remains pending.
5. **Demo Clarity:** Any presentation or demonstration before running on 20B-capable hardware must explicitly distinguish between the temporary `Qwen 2.5 1.5B` local test model and the selected primary `GPT-OSS 20B` model.

---

## 15. Day 01 Final Summary

- **What We Achieved Today:** Built and documented the complete 10-phase TruthGuard POC, diagnosed hardware limitations honestly, migrated the entire LLM layer from Ollama to **`llama.cpp`**, verified live end-to-end execution on local CPU, and updated all documentation and tests.
- **Technologies Integrated:** `llama.cpp` (`b12858`), GGUF model loading, `httpx`, `openai/gpt-oss-20b` (configured primary target), `Qwen 2.5 1.5B Q4_K_M` (local test GGUF), Python 3.12, Streamlit, Plotly, PyMuPDF, Sentence Transformers (`all-MiniLM-L6-v2`), ChromaDB, `rank-bm25`, Pydantic v2, SQLite, and `pytest`.
- **Features Working:** PDF/TXT upload & validation, metadata extraction/editing, hybrid ChromaDB + BM25 search, Synthesizer + Critic structured JSON generation, deterministic conflict/supersession/applicability resolution (`RESOLVED` & `UNRESOLVED`), SQLite Evidence Ledger, and all 6 Streamlit UI pages.
- **Tests Passed:** **51/51** automated pytest tests (`24.39s`) + **live `llama-server.exe` integration** (`scripts/check_llm.py` and `scripts/test_live_llama.py` passing `RESOLVED` Leave and `UNRESOLVED` Travel flows).
- **Remaining Work & Day 02 Goals:**
  1. Provision/access a >=16–24 GB VRAM or >=24–32 GB RAM machine and place `gpt-oss-20b-mxfp4.gguf` in `E:\PROJECTS\Models\GPT-OSS-20B\`.
  2. Run `scripts/check_llm.py`, `scripts/test_live_llama.py`, and `scripts/run_evaluation.py --repeats 3` against live `openai/gpt-oss-20b` and record actual benchmark metrics in `docs/model_evaluation.md`.
  3. Rehearse the 20-minute Stage 2 live pitch and push the repository cleanly to GitHub.
