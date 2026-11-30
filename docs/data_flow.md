# TruthGuard – System Architecture & Data Flow Diagrams

This guide walks through all **9 TruthGuard architecture and data-flow diagrams** in simple, plain English.

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    U["User"] --> ST["Streamlit Interface (app.py)"]
    ST --> RET["Agent 1: Retriever Agent"]
    RET --> SYN["Agent 2: Synthesizer Agent (openai/gpt-oss-20b via llama.cpp)"]
    SYN --> CRI["Agent 3: Critic / Adversary Agent (openai/gpt-oss-20b via llama.cpp)"]
    RET --> CRI
    CRI --> RES["Agent 4: Resolution Engine (Python Rules)"]
    RES --> LED[("Conflict-Aware Evidence Ledger (SQLite)")]
    RES --> OUT["Verified Answer or Unresolved Conflict"]
    OUT --> U
```

**Simple Explanation:**
Instead of letting one AI immediately answer your question, TruthGuard passes your question through an assembly line of checks. First, the **Retriever** gathers matching passages. Second, the **Synthesizer** drafts an answer. Third, the **Critic** challenges that draft to spot lies, contradictions, or outdated policies. Fourth, the **Resolution Engine** applies strict Python rules to pick the true policy—or refuses to guess if sources are tied. Finally, every decision is saved in the **Evidence Ledger**.

---

## 2. Logical / Functional Architecture

```mermaid
flowchart TB
    subgraph UI["Presentation Layer (ui/)"]
        D["Dashboard"]
        DM["Document Management"]
        ASK["Ask TruthGuard"]
        EV["Evidence Viewer"]
        CM["Conflict Visualization"]
        EL["Evidence Ledger"]
    end

    subgraph SVC["Service Orchestration (src/answer/)"]
        TGS["TruthGuardService"]
    end

    subgraph CORE["Processing & Verification Core"]
        ING["Ingestion Pipeline (src/ingestion/)"]
        RET["Hybrid Retriever (src/retrieval/)"]
        AGN["Synthesizer & Critic (src/agents/)"]
        VER["Deterministic Verifiers (src/verification/)"]
    end

    subgraph INFRA["Infrastructure & Persistence"]
        LLM["llama.cpp Client & Parser (src/llm/)"]
        DB[("SQLite Database")]
        VEC[("ChromaDB Vector Store")]
    end

    UI --> TGS
    TGS --> ING
    TGS --> RET
    TGS --> AGN
    TGS --> VER
    TGS --> DB
    ING --> DB
    RET --> VEC
    RET --> DB
    AGN --> LLM
```

**Simple Explanation:**
Each folder in TruthGuard has one clear job. The `ui/` folder only draws screens. `TruthGuardService` coordinates the workflow. `ingestion/` reads and cleans files, `retrieval/` finds matching passages, `agents/` talks to the local `llama.cpp` server (`openai/gpt-oss-20b`), `verification/` enforces deterministic rules, and `llm/` + SQLite + ChromaDB handle local HTTP model calls and storage.

---

## 3. Multi-Agent Interaction Diagram

```mermaid
flowchart LR
    Q["User Question"] --> A1["Agent 1: Retriever"]
    A1 -->|"Passages + Dates + Versions + Authority"| A2["Agent 2: Synthesizer"]
    A2 -->|"Candidate Answer + Claims"| A3["Agent 3: Critic / Adversary"]
    A1 -->|"Raw Evidence for Cross-Check"| A3
    A3 -->|"Verification Report (Conflicts, Staleness, Claim Statuses)"| A4["Agent 4: Resolution Engine"]
    A4 -->|"RESOLVED (Cited Winner)"| R1["Present Verified Answer"]
    A4 -->|"UNRESOLVED (Conflicting Sides)"| R2["Escalate for Human Review"]
```

**Simple Explanation:**
Think of the four agents like a courtroom:
- **Agent 1 (Investigator):** Collects all relevant policy pages and their dates/versions.
- **Agent 2 (Drafter):** Writes a first draft answer and lists every factual claim. It is *not* allowed to decide who wins a dispute.
- **Agent 3 (Cross-Examiner):** Tries to break the draft by asking whether numbers disagree, whether a rule is outdated, or whether a claim has no proof.
- **Agent 4 (Judge):** Uses repeatable Python rules (authority, explicit supersession, applicability, dates) to deliver either a verified answer or an `UNRESOLVED` ruling.

---

## 4. Document Ingestion Flowchart

```mermaid
flowchart TD
    A["Upload PDF or TXT Document"] --> B["File Validation (Extension, Size, Magic Bytes, Safe Name)"]
    B -->|Invalid| ERR["Reject with FileValidationError"]
    B -->|Valid| C["Text Extraction (PyMuPDF or UTF-8 Decode)"]
    C -->|Encrypted or Corrupt| ERR2["Reject with ExtractionError"]
    C -->|Success| D["Text Cleaning (Unicode, Line-Wrap Hyphens, Whitespace)"]
    D --> E["Chunking (Overlapping 500-char Passages)"]
    E --> F["Metadata Extraction (Type, Version, Dates, Authority, Supersedes)"]
    F --> G["Save Document & Chunks to SQLite"]
    G --> H["Generate Embeddings (all-MiniLM-L6-v2)"]
    H --> I["Store Vectors in ChromaDB & Refresh BM25 Index"]
    I --> J["Ready for Retrieval"]
```

**Simple Explanation:**
Before TruthGuard can answer questions, uploaded files go through a safety and indexing pipeline. Bad or fake files are blocked immediately. Clean text is broken into small overlapping paragraphs (chunks), tagged with version/date/authority metadata, saved in SQLite, converted into semantic vectors in ChromaDB, and indexed for exact BM25 keyword search.

---

## 5. Question-Answering Sequence Diagram

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant Svc as TruthGuardService
    participant Ret as RetrieverAgent
    participant Syn as SynthesizerAgent (llama.cpp)
    participant Cri as CriticAgent (llama.cpp)
    participant Res as ResolutionEngine
    participant Led as LedgerService (SQLite)

    User->>UI: Submit question
    UI->>Svc: ask(question, user_applicability)
    Svc->>Ret: retrieve(question)
    Ret-->>Svc: Ranked RetrievedEvidence + Metadata
    Svc->>Syn: synthesize(question, evidence)
    Syn-->>Svc: Candidate Answer + Claims
    Svc->>Cri: verify(question, candidate, evidence)
    Cri-->>Svc: VerificationReport (Conflicts, Staleness, Claim Statuses)
    Svc->>Res: resolve(question, evidence, candidate, report)
    Res-->>Svc: ResolutionResult (RESOLVED or UNRESOLVED)
    Svc->>Led: record_verification(...)
    Led-->>Svc: LedgerEntry (ledger_id, timestamp)
    Svc-->>UI: TruthGuardResponse
    UI-->>User: Display Verified Answer or Conflict Warning
```

**Simple Explanation:**
This timeline shows the exact order of messages for one user question. Notice that **Retriever** runs first, then **Synthesizer** (`llama.cpp`), then **Critic** (`llama.cpp`), then **ResolutionEngine** (Python rules), and finally **LedgerService** writes the permanent audit entry before the screen updates.

---

## 6. Conflict Detection Flowchart

```mermaid
flowchart TD
    A["Retrieved Passages + Candidate Claims"] --> B["Deterministic Numeric & Currency Scan"]
    A --> C["Deterministic Explicit Supersession Scan"]
    A --> D["Deterministic Temporal & Version Check"]
    B --> E["Critic Agent LLM Audit (openai/gpt-oss-20b via llama.cpp)"]
    C --> E
    D --> E
    E --> F["Check Semantic, Opposite, Instruction & Applicability Conflicts"]
    F --> G["Verify Each Claim Status (SUPPORTED / CONTRADICTED / UNSUPPORTED / UNCERTAIN)"]
    G --> H{"Any SUPPORTED Claim Missing Evidence?"}
    H -->|Yes| I["Guardrail: Downgrade to UNSUPPORTED"]
    H -->|No| J["Keep Verified Claim Status"]
    I --> K["Merge Deterministic + LLM Findings into VerificationReport"]
    J --> K
```

**Simple Explanation:**
Conflict detection uses a two-layer safety net. First, fast Python detectors catch exact number/dollar disagreements (`10` vs `15` vs `12` days; `$60` vs `$45`) and explicit *"supersedes"* phrases. Next, `openai/gpt-oss-20b` (via `llama.cpp`) acts as an adversarial critic to catch meaning-based contradictions and unsupported assumptions. Finally, a code guardrail ensures no claim can ever stay `SUPPORTED` unless real retrieved evidence backs it.

---

## 7. Resolution Decision Flowchart

```mermaid
flowchart TD
    A["VerificationReport + Retrieved Documents"] --> B{"Is Evidence Empty or Insufficient?"}
    B -->|Yes| U1["Return UNRESOLVED (Insufficient Evidence)"]
    B -->|No| C["Disqualify Explicitly Superseded Docs (Reason: SUPERSEDED)"]
    C --> D["Filter Active Docs by User Applicability"]
    D --> E{"Do Active Conflicting Docs Differ in Specific Applicability Without User Context?"}
    E -->|Yes| U2["Return UNRESOLVED (Conditional Applicability)"]
    E -->|No| F["Rank Active Docs by Authority Hierarchy"]
    F --> G{"Do 2+ Top-Authority Docs Directly Conflict Without Supersession?"}
    G -->|Yes| U3["Return UNRESOLVED (Equal-Authority Conflict)"]
    G -->|No| H{"Is At Least 1 Claim SUPPORTED by Top-Authority Doc?"}
    H -->|No| U4["Return UNRESOLVED (Unsupported Claims)"]
    H -->|Yes| R["Return RESOLVED (Cite Primary Source + Flag Lower-Authority Conflicts)"]
```

**Simple Explanation:**
The Resolution Engine never guesses and never assumes the newest date automatically wins. It eliminates explicitly superseded documents first, checks whether policies apply to different employee groups, compares official authority (for example, an official Policy beats an informational FAQ even if the FAQ is newer), and only returns `RESOLVED` when one authoritative position survives with verified support.

---

## 8. Evidence Ledger Data Flow

```mermaid
flowchart LR
    Q["User Question"] --> LED["LedgerService.record_verification()"]
    SYN["Candidate Answer & Claims"] --> LED
    CRI["VerificationReport & Conflicts"] --> LED
    RES["ResolutionResult & DocumentDecisions"] --> LED
    LED --> T1[("evidence_ledger Table (Question, Answers, Status, Critique, Latency)")]
    LED --> T2[("ledger_source_decisions Table (Doc, Version, Dates, Decision, Reason Code)")]
    T1 --> UI["Evidence Viewer / Conflict Map / Evidence Ledger UI"]
    T2 --> UI
```

**Simple Explanation:**
Every verification run writes two linked SQLite tables: `evidence_ledger` (the overall question, candidate answer, final verdict, and full JSON trace) and `ledger_source_decisions` (one row per document showing `SUPPORTED`, `SUPERSEDED`, `CONTRADICTED`, `UNSUPPORTED`, or `UNRESOLVED`). This powers the Dashboard charts, Evidence Viewer, Conflict Visualization, and audit export.

---

## 9. Deployment Architecture

```mermaid
flowchart TB
    subgraph Client["User Machine (Windows 11)"]
        BR["Web Browser (http://localhost:8501)"]
    end

    subgraph AppNode["TruthGuard Application Process (.venv Python 3.12)"]
        ST["Streamlit Server"]
        CORE["TruthGuard Core (Ingestion, Retrieval, Agents, Resolver)"]
        DB[("SQLite (data/truthguard.db)")]
        CH[("ChromaDB (data/chroma_db)")]
    end

    subgraph LLMNode["llama.cpp Local Server (Local or LAN Host)"]
        OL["llama-server.exe HTTP API (http://127.0.0.1:8080)"]
        MOD[("GGUF Models Store (E:/PROJECTS/Models/)")]
    end

    BR <-->|"HTTP / WebSocket"| ST
    ST --> CORE
    CORE <--> DB
    CORE <--> CH
    CORE <-->|"OpenAI-Compatible HTTP + JSON Schema"| OL
    OL <--> MOD
```

**Simple Explanation:**
TruthGuard runs locally on Python 3.12 with zero cloud lock-in and zero API keys. Streamlit serves the UI on port `8501`, SQLite and ChromaDB store data locally on disk, and `llama-server.exe` serves GGUF models (`openai/gpt-oss-20b` on target >=16–32 GB hardware, or the lightweight test GGUF on a 13.85 GB laptop) over HTTP on port `8080`. Because `LLAMA_SERVER_URL` is configurable in `.env`, the heavy 20B model can also run on a separate GPU/high-RAM workstation while keeping the UI lightweight on a standard laptop.
