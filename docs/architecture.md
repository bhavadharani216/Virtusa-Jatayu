# TruthGuard-MultiAgentQA-AD-v1.0
# Architecture Document for TruthGuard – Adversarial Verification for Multi-Agent Document Q&A

**Template Reference:** Virtusa Architecture Document Template (`TMP-AD-AD-5-002`)  
**Competition:** Virtusa Jatayu Season 6 – Stage 2 Solution Building (Theme: Forward Deployment Engineer)  
**Document Version:** v1.0  
**Date:** 2026-11-30  

---

## Document Revisions

| Date | Version | Description | Author |
|---|---|---|---|
| 2026-11-30 | v1.0 | Initial Stage 2 POC Architecture Document for TruthGuard | TruthGuard Team |

## Document Approval

| Client / Jury Review | Engineering Team |
|---|---|
| Signature: ______________________ | Signature: ______________________ |
| Date: __________________________ | Date: __________________________ |
| Name: Virtusa Jatayu Evaluation Panel | Name: TruthGuard Team |

---

## 1. Introduction

### 1.1 Purpose
This document provides the complete architectural specification for **TruthGuard**, an AI-based multi-agent document question-answering and verification Proof of Concept (POC). Unlike conventional Retrieval-Augmented Generation (RAG) chatbots that retrieve passages and immediately summarize them, TruthGuard verifies evidence *before* presenting an answer—detecting contradictions, identifying outdated or superseded policies, auditing unsupported claims, and maintaining a persistent Conflict-Aware Evidence Ledger.

### 1.2 Scope

**Implemented POC Scope (Stage 2):**
- Local-first Python application with a 6-page Streamlit demonstration interface (`app.py`, `ui/`).
- Document ingestion pipeline for `.pdf` (PyMuPDF) and `.txt` files with security validation, text cleaning, overlapping chunking, heuristic metadata extraction, and SQLite persistence (`src/ingestion/`, `src/utils/`).
- Hybrid Retrieval Agent combining Sentence-Transformer embeddings (`all-MiniLM-L6-v2`) in ChromaDB with BM25 keyword retrieval (`src/retrieval/`).
- Centralized `llama.cpp` LLM integration (`src/llm/llama_client.py`) configured for OpenAI **GPT-OSS 20B** (`openai/gpt-oss-20b`) over a local OpenAI-compatible HTTP endpoint with Pydantic JSON schema validation, retry handling, timeouts, and prompt-injection delimiters (`src/llm/`, `src/agents/prompts.py`).
- Separate **Synthesizer Agent** (`src/agents/synthesizer.py`) and **Adversarial Critic Agent** (`src/agents/critic.py`).
- Deterministic Python **Resolution Engine** (`src/verification/`) evaluating explicit supersession, applicability, source authority, dates, and versions to produce `RESOLVED` or `UNRESOLVED` outcomes.
- SQLite **Conflict-Aware Evidence Ledger** (`src/ledger/`) storing claims, decisions, and reason codes (`SUPPORTED`, `SUPERSEDED`, `CONTRADICTED`, `UNSUPPORTED`, `UNRESOLVED`).
- Evaluation harness (`src/evaluation/`, `scripts/run_evaluation.py`) and 51 automated pytest tests (`tests/`).

**Out of Scope for POC / Planned for Stage 3 (Industrialization):**
- Multi-user authentication, Role-Based Access Control (RBAC), and SSO integration.
- Enterprise OCR for scanned image PDFs and automated connectors (SharePoint, Confluence, Google Drive).
- Distributed deployment on dedicated GPU cluster / container orchestration.
- Live hardware benchmarking of `openai/gpt-oss-20b` (requires >=16–24 GB VRAM or >=24–32 GB RAM host; see Section 6). Local laptop integration is verified live using `llama.cpp` + an approved lightweight test GGUF (`qwen2.5-1.5b-instruct-q4_k_m.gguf`).

### 1.3 Definitions, Acronyms and Abbreviations

| Term / Acronym | Definition |
|---|---|
| **TruthGuard** | Adversarial Verification for Multi-Agent Document Q&A system |
| **RAG** | Retrieval-Augmented Generation |
| **LLM** | Large Language Model |
| **GPT-OSS 20B** | OpenAI open-weight 20B parameter Mixture-of-Experts model (`openai/gpt-oss-20b` GGUF) |
| **`llama.cpp`** | Standalone local C++ inference server (`llama-server.exe`) exposing OpenAI-compatible HTTP/JSON endpoints |
| **BM25** | Best Matching 25 — probabilistic keyword ranking algorithm |
| **ChromaDB** | Embedded open-source vector database for semantic similarity search |
| **POC** | Proof of Concept |
| **RESOLVED** | Final verdict when deterministic rules establish an authoritative, supported answer |
| **UNRESOLVED** | Final verdict when evidence is insufficient, conditional, or equal-authority sources conflict without supersession |

### 1.4 References
1. Virtusa Architecture Document Template (`TMP-AD-AD-5-002`).
2. Virtusa Jatayu Season 6 Stage Wise Overview (`Jatayu Season 6 Stage Wise Overview.pdf`).
3. TruthGuard Project Source Repository (`e:\PROJECTS\Virtusa-Jatayu`).
4. Detailed Data Flow & 9 Architecture Diagrams ([`docs/data_flow.md`](file:///e:/PROJECTS/Virtusa-Jatayu/docs/data_flow.md)).
5. Technical Stack & Licensing Assessment ([`docs/technical_stack.md`](file:///e:/PROJECTS/Virtusa-Jatayu/docs/technical_stack.md)).

---

## 2. Architectural Goals and Constraints

### 2.1 Reusability
Core domain modules (`src/ingestion/`, `src/retrieval/`, `src/llm/`, `src/agents/`, `src/verification/`, `src/ledger/`, `src/answer/`) are completely decoupled from the Streamlit UI (`ui/`). The `TruthGuardService` class can be reused directly behind a FastAPI REST API, CLI batch script, or Slack/Teams bot in Stage 3 without rewriting business logic.

### 2.2 Scalability
- **Current POC:** Embedded SQLite (`truthguard.db`) and local ChromaDB (`data/chroma_db/`) scale smoothly for hundreds to a few thousand policy documents on a single machine.
- **Constraint:** Local LLM inference latency scales with context length and available VRAM/RAM. Moving `llama-server.exe` to a dedicated GPU/high-RAM machine requires changing only `LLAMA_SERVER_URL` in `.env`.

### 2.3 Customizability
- Model selection, timeout, temperature, context window (`num_ctx`), and retry count are centralized in `src/llm/model_config.py` and `.env`.
- Chunk sizes, hybrid retrieval weights (`semantic_weight`, `keyword_weight`), and upload limits are centralized in `config/settings.py`.
- Document metadata (version, effective date, authority level, applicability, supersedes) can be edited directly in the UI without re-uploading files.

### 2.4 Extendibility
- New file formats (e.g., `.docx`, `.md`) only require adding an extractor function in `src/ingestion/` and updating `allowed_extensions`.
- Additional deterministic checks (e.g., regional jurisdiction rules, effective-date expiry rules) can be plugged into `src/verification/` without modifying the LLM prompts or UI.

### 2.5 Use of Existing Business Logic
TruthGuard is a greenfield POC built around established open-source primitives (`PyMuPDF`, `SentenceTransformers`, `ChromaDB`, `BM25Okapi`, `Pydantic`, `SQLite`) rather than re-implementing vector math, PDF parsing, or token ranking.

### 2.6 Time to Market
Built for the 4-week Jatayu Season 6 Stage 2 timeline by adopting Streamlit for rapid 6-page UI delivery and SQLite/ChromaDB for zero-infrastructure persistence.

### 2.7 Portability
Pure Python 3.12+ codebase with path handling via `pathlib.Path`. Tested on Windows 11 and portable to Linux/macOS or Docker containers without OS-specific code.

### 2.8 Availability
- Local-first operation with zero dependency on external paid cloud APIs.
- Graceful degradation: if `llama-server.exe` is offline, timed out, or returns invalid JSON, the UI and service raise structured `LLMError` exceptions (`LLMConnectionError`, `LLMTimeoutError`, `LLMModelNotFoundError`, `LLMResponseError`) without crashing or corrupting the Evidence Ledger.

### 2.9 Performance
- Deterministic ingestion, BM25, ChromaDB query, and Resolution Engine run in milliseconds (measured ~25–107 ms end-to-end in mocked evaluation tests on CPU).
- End-to-end live latency is dominated by the two LLM calls per query (Synthesizer + Critic) against the local `llama.cpp` server.

### 2.10 Critical Security & Trust Goals
- **Evidence-First Verification:** Never silently hide contradictions or fabricate citations.
- **Prompt Injection Defense:** Retrieved document chunks are isolated in sanitized XML tags (`<retrieved_evidence>`, `<document_chunk>`) and treated strictly as untrusted data.
- **No Unbacked Claims:** The Critic Agent enforces a deterministic guardrail downgrading any `SUPPORTED` claim lacking verified retrieved document/chunk IDs to `UNSUPPORTED`.
- **Upload Safety:** Filename sanitization prevents path traversal; PDF magic-byte and size checks block malformed/oversized uploads.

---

## 3. Productization Assessment

### 3.1 Re-Usable Components
- `LlamaCppClient` + `parse_structured_response` (reusable Pydantic-enforced `llama.cpp` HTTP wrapper).
- `RetrieverAgent` (reusable hybrid semantic + BM25 search with metadata sync).
- `ResolutionEngine` + `LedgerService` (reusable policy-precedence & audit-logging engine for any regulated Q&A domain: HR, legal, healthcare, compliance).

### 3.2 Architectural Frameworks
- **Pydantic v2:** Enforces typed contracts across every layer (ingestion metadata, chunks, retrieved evidence, Synthesizer output, Critic verification report, Resolution result, Evidence Ledger).
- **Layered Service Pattern:** `UI Layer (ui/)` -> `Orchestration Layer (src/answer/)` -> `Domain Agents & Verification (src/agents/, src/verification/, src/retrieval/)` -> `Data & LLM Adapters (src/ledger/, src/ingestion/, src/llm/)`.

### 3.3 Open Source and COTS Products

| Component | Product / Library | License | Cost | Role in TruthGuard |
|---|---|---|---|---|
| Primary LLM | OpenAI GPT-OSS 20B (`openai/gpt-oss-20b`) | Apache 2.0 | ₹0 (local compute) | Candidate synthesis & adversarial critique |
| LLM Runtime | `llama.cpp` (`llama-server.exe`) | MIT | ₹0 | Local GGUF model serving over OpenAI-compatible HTTP |
| UI Framework | Streamlit | Apache 2.0 | Free | 6-page interactive POC web app |
| PDF Extraction | PyMuPDF (`pymupdf`) | AGPL-3.0 (commercial license option) | Free for OSS/POC | Fast PDF text extraction |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) | Apache 2.0 | Free | Local 384-dim semantic vectors |
| Vector DB | ChromaDB | Apache 2.0 | Free | Persistent local vector store |
| Keyword Search | `rank-bm25` | Apache 2.0 | Free | Lexical/numeric BM25 scoring |
| Validation | Pydantic | MIT | Free | Schema validation & JSON enforcement |
| Database | SQLite (`sqlite3`) | Public Domain | Free | Document metadata & Evidence Ledger |
| Testing | `pytest` & `psutil` | MIT / BSD-3 | Free | Automated tests & resource metrics |

*(Note on PyMuPDF licensing: AGPL-3.0 applies to open-source/POC distribution; commercial redistribution in Stage 3+ would either purchase a commercial Artifex license or swap `pdf_extractor.py` to `pypdf` [BSD-3].)*

---

## 4. System Architecture

### 4.1 Overview
TruthGuard separates **answer generation** from **adversarial verification** and **final precedence resolution**.

```mermaid
flowchart LR
    U["User"] --> UI["Streamlit UI (6 Pages)"]
    UI --> Svc["TruthGuardService Orchestrator"]
    Svc --> R["1. Retriever Agent (ChromaDB + BM25)"]
    R --> S["2. Synthesizer Agent (openai/gpt-oss-20b via llama.cpp)"]
    S --> C["3. Critic / Adversary Agent (openai/gpt-oss-20b via llama.cpp)"]
    R --> C
    C --> E["4. Resolution Engine (Deterministic Python Rules)"]
    E --> L[("5. Conflict-Aware Evidence Ledger (SQLite)")]
    E --> UI
```

### 4.2 Logical / Functional View
The system is organized into five decoupled functional layers:
1. **Presentation Layer (`app.py`, `ui/`):** 6 Streamlit pages for Dashboard, Document Management, Ask TruthGuard, Evidence Viewer, Conflict Visualization, and Evidence Ledger.
2. **Orchestration Layer (`src/answer/`):** Coordinates ingestion, indexing, Q&A execution, latency timing, and ledger persistence.
3. **Cognitive & Verification Layer (`src/agents/`, `src/verification/`):** Dual-prompt LLM reasoning (`SynthesizerAgent`, `CriticAgent`) paired with deterministic conflict, temporal, supersession, and resolution rules.
4. **Retrieval & Ingestion Layer (`src/ingestion/`, `src/retrieval/`):** File validation, PyMuPDF extraction, text cleaning, chunking, metadata extraction, Sentence-Transformer embeddings, ChromaDB, and BM25.
5. **Infrastructure & Persistence Layer (`src/llm/`, `src/ledger/`, `src/utils/`, `config/`):** Centralized `llama.cpp` HTTP client, Pydantic JSON parser, SQLite repositories, and metadata-safe logging.

```mermaid
flowchart TB
    subgraph Presentation["Presentation Layer (Streamlit)"]
        P1["Dashboard"]
        P2["Document Management"]
        P3["Ask TruthGuard"]
        P4["Evidence Viewer"]
        P5["Conflict Visualization"]
        P6["Evidence Ledger"]
    end

    subgraph Orchestration["Orchestration Layer"]
        TGS["TruthGuardService"]
    end

    subgraph Agents["Multi-Agent & Verification Layer"]
        RET["RetrieverAgent"]
        SYN["SynthesizerAgent"]
        CRI["CriticAgent"]
        RES["ResolutionEngine"]
    end

    subgraph Infra["Data, Storage & LLM Runtime"]
        SQL[("SQLite (Documents + Ledger)")]
        CHR[("ChromaDB Vector Index")]
        BM["BM25 Index"]
        LCPP["llama.cpp Server (openai/gpt-oss-20b)"]
    end

    Presentation --> TGS
    TGS --> RET
    TGS --> SYN
    TGS --> CRI
    TGS --> RES
    RET --> CHR
    RET --> BM
    RET --> SQL
    SYN --> LCPP
    CRI --> LCPP
    TGS --> SQL
```

### 4.3 Use Case View

```mermaid
flowchart LR
    Actor["Employee / Compliance Reviewer / Demo Judge"]
    UC1["Upload Policy & FAQ Documents"]
    UC2["Edit Version & Supersession Metadata"]
    UC3["Ask Policy Question"]
    UC4["Inspect Resolved Answer & Citations"]
    UC5["Review Unresolved Conflict Warning"]
    UC6["Audit Conflict-Aware Evidence Ledger"]

    Actor --> UC1
    Actor --> UC2
    Actor --> UC3
    UC3 --> UC4
    UC3 --> UC5
    Actor --> UC6
```

### 4.4 Implementation / System View

```text
Virtusa-Jatayu/
├── app.py                              # Streamlit entrypoint & sidebar status
├── config/settings.py                  # Paths, chunking, upload & retrieval settings
├── src/
│   ├── utils/                          # file_validation.py, logging_config.py
│   ├── llm/                            # model_config.py, output_parser.py, llama_client.py
│   ├── ingestion/                      # pdf_extractor.py, text_cleaner.py, chunker.py, metadata_manager.py, pipeline.py
│   ├── retrieval/                      # embeddings.py, vector_store.py, keyword_search.py, retriever.py
│   ├── agents/                         # prompts.py, synthesizer.py, critic.py
│   ├── verification/                   # models.py, contradiction_detector.py, temporal_checker.py, supersession_checker.py, resolution_engine.py
│   ├── ledger/                         # ledger_models.py, ledger_service.py
│   ├── answer/                         # answer_generator.py (TruthGuardService)
│   └── evaluation/                     # evaluator.py
├── ui/                                 # home.py, upload_page.py, chat_page.py, evidence_page.py, conflict_map.py, ledger_page.py
├── scripts/                            # check_llm.py, create_sample_data.py, run_evaluation.py
├── data/                               # sample_documents/, evaluation/, uploads/, chroma_db/, truthguard.db
└── tests/                              # 51 automated pytest tests across 9 test files
```

### 4.5 Process / Thread View
- **Execution Model:** Synchronous request-response pipeline executed inside Python per user query (`Retriever -> Synthesizer -> Critic -> ResolutionEngine -> LedgerService`).
- **Why sequential rather than parallel for Synthesizer -> Critic:** The Critic's adversarial audit requires the Synthesizer's candidate answer and extracted claims as input, while the Resolution Engine requires the Critic's `VerificationReport`.
- Detailed flowcharts and sequence diagrams for Ingestion, Q&A, Conflict Detection, Resolution, and Ledger Data Flow are provided in [`docs/data_flow.md`](file:///e:/PROJECTS/Virtusa-Jatayu/docs/data_flow.md).

### 4.6 Deployment View

```mermaid
flowchart TB
    subgraph Host["Local Host or Dedicated GPU Workstation"]
        Browser["Web Browser (localhost:8501)"]
        ST["Streamlit Server (.venv Python 3.12)"]
        App["TruthGuard Core Engine"]
        SQL[("SQLite DB (E:/PROJECTS/Virtusa-Jatayu/data/truthguard.db)")]
        Chroma[("ChromaDB (E:/PROJECTS/Virtusa-Jatayu/data/chroma_db)")]
        LlamaSrv["llama.cpp Server (127.0.0.1:8080 or LLAMA_SERVER_URL)"]
        Models[("GGUF Models Store (E:/PROJECTS/Models/GPT-OSS-20B/)")]
    end

    Browser <-->|"HTTP / WebSocket"| ST
    ST --> App
    App <--> SQL
    App <--> Chroma
    App <-->|"OpenAI-Compatible HTTP + JSON Schema"| LlamaSrv
    LlamaSrv <--> Models
```

---

## 5. General Architecture for Core Technical Services

### 5.1 Persistence
- **SQLite (`truthguard.db`):** Stores normalized tables `documents`, `document_chunks`, `evidence_ledger`, and `ledger_source_decisions` with foreign-key cascading deletes.
- **ChromaDB (`data/chroma_db/`):** Persists dense vector embeddings (`all-MiniLM-L6-v2`) and sanitized scalar metadata for cosine similarity search.

### 5.2 Inter-process Communication
- **Python Modules:** Direct typed Pydantic object passing in-process (`RetrievedEvidence`, `SynthesizerOutput`, `VerificationReport`, `ResolutionResult`, `LedgerEntry`).
- **`llama.cpp` Runtime:** Local or LAN HTTP/JSON communication via `httpx` to `llama-server.exe` (`/health`, `/v1/models`, `/v1/chat/completions`), configurable via `LLAMA_SERVER_URL` with zero API keys.

### 5.3 Authentication and Authorization
- **POC Scope:** Local single-user demonstration environment (no user accounts or login wall).
- **Stage 3 Plan:** Add OAuth2/OIDC authentication and document-level access-control filtering inside `RetrieverAgent` so employees only retrieve policies authorized for their role/region.

### 5.4 Error Handling
- **Validation & Ingestion Errors:** `FileValidationError` (oversized, invalid extension, path traversal, binary null bytes, missing `%PDF-` signature) and `ExtractionError` (encrypted, empty, or corrupted PDF).
- **LLM Errors:** Custom hierarchy `LLMError` -> `LLMConnectionError`, `LLMTimeoutError`, `LLMModelNotFoundError`, `LLMResponseError` with automatic JSON-repair retries (`max_retries=2`).

### 5.5 Logging
Configured in `src/utils/logging_config.py` writing to console and `logs/truthguard.log`. Logs operational metadata (`doc_id`, `doc_name`, chunk counts, status, latency, ledger IDs) and strictly avoids dumping raw confidential document body text.

### 5.6 Transaction Management
SQLite writes (`upsert_document`, `save_chunks`, `record_verification`) execute inside `with self._connect() as conn:` context managers so each document update or ledger entry commits atomically or rolls back on failure.

### 5.7 Other Applicable Technical Services
- **Prompt Injection Protection:** `src/agents/prompts.py` sanitizes embedded closing XML tags inside untrusted document text and instructs both LLM agents to treat retrieved passages strictly as data.
- **Citation Faithfulness Guardrails:** Both `SynthesizerAgent` and `CriticAgent` strip fabricated document names/chunk IDs not present in retrieved evidence, and `CriticAgent` downgrades unbacked `SUPPORTED` claims to `UNSUPPORTED`.

---

## 6. Risks and Limitations

1. **Hardware Requirement for `openai/gpt-oss-20b` (High):** `gpt-oss-20b` (~11.3–12.1 GB in MXFP4 GGUF) requires >=16–24 GB VRAM or >=24–32 GB system RAM to avoid SSD swapping. On the inspected development laptop (`AMD Ryzen 7 5700U`, `13.85 GB` usable RAM, integrated `AMD Radeon(TM) Graphics` reserving `2.00 GB`, `1.18 GB` free on `C:`, `190.14 GB` free on `E:`), live verification uses `llama.cpp` + an approved lightweight local test GGUF (`qwen2.5-1.5b-instruct-q4_k_m.gguf`) stored on `E:`, while `openai/gpt-oss-20b` remains configured for target >=16–32 GB hosts.
2. **Heuristic Metadata Extraction Limits:** PDFs/TXTs that lack explicit date, version, or `"supersedes"` headers may have missing metadata (`None`), requiring manual entry on the Document Management page.
3. **Scanned Image PDFs:** PyMuPDF extracts embedded text only; image-only scanned PDFs are rejected rather than OCR'd in this POC.
4. **Live `gpt-oss-20b` Benchmark Pending:** All 51 pytest tests pass (mocked LLM) and live `llama.cpp` end-to-end integration passed using the small local-test GGUF (`LIVE INTEGRATION PASS: True`). Full `gpt-oss-20b` accuracy and latency benchmarks remain to be run on >=16–32 GB target hardware.
5. **Single-User Concurrency:** SQLite + in-memory BM25 index rebuilds suit single-user POC demos rather than high-concurrency multi-tenant traffic.

---

## 7. Alternative Solutions Considered

| Decision Area | Chosen Approach | Alternative Considered | Rationale |
|---|---|---|---|
| Verification Pattern | Dual-agent (`Synthesizer` + `Critic`) + Deterministic `ResolutionEngine` | Single-prompt RAG chatbot | Single-prompt RAG silently blends contradictions; separating generation, critique, and deterministic rules ensures auditability. |
| Final Decision Logic | Deterministic Python rules (`ResolutionEngine`) | Pure LLM judgment | LLM explanations cannot reliably guarantee policy-authority precedence; deterministic rules are testable and reproducible. |
| LLM Serving | Local `llama.cpp` (`openai/gpt-oss-20b` GGUF) | Cloud APIs or Ollama daemon | Native Windows C++ binary with `mmap`, zero external API costs (₹0), zero background daemon needed. |
| Frontend | Streamlit (6 pages) | React + FastAPI microservices | Rapid 4-week POC delivery in pure Python without frontend build complexity. |
| Storage | SQLite + local ChromaDB | PostgreSQL + pgvector + Redis | Zero external DB setup required for portable POC demonstrations. |

---

## Appendix

### 1. Expected Software Response
- **Resolved Conflict Query** (e.g., *"How many leave days can I carry forward?"*): Returns `RESOLVED`, states `12 leave days`, cites `HR_Policy_Revision_v2.txt` (`v2`, `2025-03-01`), marks `HR_Policy_v1.txt` as `SUPERSEDED`, flags `HR_FAQ.txt` (`15 days`) as `CONTRADICTED` (informational FAQ), and logs the complete trace to SQLite.
- **Unresolved Conflict Query** (e.g., *"What is the domestic business travel meal allowance?"*): Returns `UNRESOLVED`, presents both `$60 per day` (`Travel_Expense_Policy_Global.txt`) and `$45 per day` (`Travel_Reimbursement_Policy_Corp.txt`), explains why neither overrides the other, and recommends authorized human review.

### 2. Performance Bounds
- **Measured Offline/Mocked Pipeline Latency (51-test suite & evaluation harness):** ~25–107 ms per query on local CPU (excluding live LLM token generation and initial embedding model load).
- **Live `openai/gpt-oss-20b` Performance Bounds:** Pending measurement via `scripts/run_evaluation.py` on >=16–24 GB VRAM / >=24–32 GB RAM hardware. (Live `llama.cpp` end-to-end run with the 1.5B test GGUF measured ~70.3s on Query 1 and ~37.1s on Query 2 on Ryzen 7 5700U CPU.)

### 3. Identification of Critical Components
1. `src/llm/llama_client.py` & `src/llm/output_parser.py` (structured JSON enforcement & fault tolerance)
2. `src/retrieval/retriever.py` (hybrid retrieval preserving metadata & relative-score noise filtering)
3. `src/agents/critic.py` (adversarial audit & unbacked-claim downgrade guardrail)
4. `src/verification/resolution_engine.py` (deterministic precedence & `UNRESOLVED` safety gate)
5. `src/ledger/ledger_service.py` (SQLite audit persistence)

### 4. Review Comments on Architectural POC
- Modular Python packages (`src/`, `ui/`, `config/`, `tests/`) verified with 51 passing pytest tests plus live `llama-server.exe` integration (`scripts/check_llm.py` and `scripts/test_live_llama.py`).
- Ready for `openai/gpt-oss-20b` GGUF execution once hosted on >=16–32 GB target hardware.

### 5. Justification of Changes to Existing Architecture
Not applicable — TruthGuard is a greenfield POC built specifically for Jatayu Season 6.
