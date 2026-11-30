
# DAY 01 DEVELOPMENT LOG – TRUTHGUARD

**Project Name:** TruthGuard – Adversarial Verification for Multi-Agent Document Q&A  
**Competition:** Virtusa Jatayu Season 6 – Stage 2  
**Development Day:** Day 01  
**Date:** 30 November 2026  
**Repository:** https://github.com/bhavadharani216/Virtusa-Jatayu  
**Local Project Path:** `E:\PROJECTS\Virtusa-Jatayu`  
**Primary LLM Selected:** GPT-OSS 20B (`openai/gpt-oss-20b`)  
**Local Inference Runtime:** `llama.cpp`  
**Temporary Testing Model:** Qwen 2.5 1.5B Instruct (`Q4_K_M`)

---

# TABLE OF CONTENTS

1. Project Introduction
2. Problem Statement
3. Project Objectives
4. Existing Project Inspection
5. Hardware Analysis
6. Technology Stack and Selection
7. Understanding LLM, Runtime, GGUF and Quantization
8. Why We Selected llama.cpp Instead of Ollama
9. GPT-OSS 20B and Qwen 2.5 1.5B
10. TruthGuard System Architecture
11. How TruthGuard Works – Complete Workflow
12. Multi-Agent System Explanation
13. Conflict Detection and Resolution
14. Implementation Work Completed on Day 1
15. Files Created, Modified and Removed
16. Features and Improvements
17. Model Loading and Inference Process
18. Commands Used
19. Testing and Results
20. Performance Observations
21. Limitations and Challenges
22. Pending Work
23. Day 2 Plan
24. Day 1 Final Summary
25. Important Technical Terms
26. References

---

# 1. PROJECT INTRODUCTION

## 1.1 What Is TruthGuard?

TruthGuard is an AI-powered, multi-agent document question-answering and verification system.

It is designed to answer questions using multiple documents while identifying:

- Contradictory information.
- Outdated policies and documents.
- Superseded versions.
- Unsupported statements.
- Conflicting values, dates and instructions.
- Situations where the available evidence is insufficient to provide a reliable answer.

TruthGuard does not simply retrieve documents and generate an answer. It also checks whether the generated answer is supported by the retrieved evidence.

The project uses a combination of:

- Large Language Models (LLMs).
- Retrieval-Augmented Generation (RAG).
- Hybrid information retrieval.
- Multiple AI agents.
- Deterministic rule-based verification.
- Evidence tracking and audit logging.

The backend is developed using Python, and the user interface is built using Streamlit.

The selected primary language model is GPT-OSS 20B, which is intended to run locally through llama.cpp.

**Important Day 1 status:** GPT-OSS 20B has been selected as the primary model, but it has not yet been downloaded or live-tested on the development laptop. Live integration testing was performed using Qwen 2.5 1.5B Instruct.

## 1.2 What Does TruthGuard Do?

Suppose an organization has three documents:

| Document | Date | Information |
|---|---|---|
| HR Policy v1 | January 2025 | Employees can carry forward 10 leave days |
| HR FAQ | February 2025 | Employees can carry forward 15 leave days |
| HR Policy Revision v2 | March 2025 | Employees can carry forward 12 leave days; explicitly supersedes v1 |

A normal document chatbot might retrieve all three documents and generate an incorrect or confusing answer.

TruthGuard checks the evidence and document relationships.

Expected result:

- Final answer: 12 leave days.
- HR Policy Revision v2: Selected as the applicable source.
- HR Policy v1: Marked as SUPERSEDED.
- HR FAQ: Flagged as CONTRADICTED because it disagrees with the selected authoritative revision.

Another example:

Two equally authoritative travel policies state different meal allowances:

- Policy A: $60 per day.
- Policy B: $45 per day.

If neither policy explicitly replaces the other and there is no reliable precedence rule, TruthGuard should not randomly select one.

Expected result: UNRESOLVED.

This is one of the most important principles of TruthGuard:

**When evidence is insufficient or conflicting, the system should communicate uncertainty instead of inventing an answer.**

---

# 2. PROBLEM STATEMENT

Organizations maintain large collections of documents, including:

- Policy documents.
- HR manuals.
- Frequently Asked Questions.
- Department guidelines.
- Financial instructions.
- Internal notices.
- Revised documents.
- Older versions of policies.

The same information may appear differently across multiple documents.

Traditional RAG systems generally retrieve relevant text and pass it to an LLM to generate an answer. However, retrieval alone does not guarantee that the selected information is correct, current or authoritative.

Some common problems are:

1. An outdated document may be retrieved.
2. Two documents may contain contradictory information.
3. A newer document may not necessarily be authoritative.
4. A model may confidently generate an unsupported answer.
5. The system may fail to explain why one source was selected over another.
6. Users may not be able to trace the evidence behind an answer.

TruthGuard addresses these issues by introducing adversarial verification and deterministic conflict resolution.

---

# 3. PROJECT OBJECTIVES

The main objectives are:

1. Accept and process multiple PDF and TXT documents.
2. Extract text and relevant document metadata.
3. Divide documents into smaller searchable chunks.
4. Retrieve relevant information using semantic and keyword search.
5. Generate an initial answer using a Synthesizer Agent.
6. Verify the answer using a Critic or Adversary Agent.
7. Identify contradictory, outdated and superseded information.
8. Apply deterministic rules to resolve document conflicts.
9. Avoid guessing when evidence is insufficient.
10. Generate answers with supporting citations.
11. Store verification decisions in a Conflict-Aware Evidence Ledger.
12. Provide an interface for users to upload documents, ask questions and inspect evidence.

---

# 4. EXISTING PROJECT INSPECTION

## 4.1 Initial Repository Inspection

The first activity on Day 1 was inspecting the existing GitHub repository and its source-code structure.

Repository:

https://github.com/bhavadharani216/Virtusa-Jatayu

The existing project already contained the main TruthGuard modules, including document ingestion, retrieval, agents, verification, storage, evaluation, scripts and Streamlit UI.

The existing implementation initially used Ollama for local LLM communication.

Before changing the LLM integration, the existing architecture and Ollama-related dependencies were inspected.

## 4.2 Existing Folder Structure

The repository contains the following major directories:

| Folder | Purpose |
|---|---|
| `config/` | Application configuration and settings |
| `data/` | Application data and local storage |
| `docs/` | Technical documentation and diagrams |
| `scripts/` | Setup, testing and evaluation scripts |
| `src/` | Main Python application logic |
| `tests/` | Automated tests |
| `ui/` | Streamlit interface components |

Important source modules:

| Module | Responsibility |
|---|---|
| `src/ingestion/` | Document validation, extraction and preprocessing |
| `src/retrieval/` | Embeddings, vector search and keyword retrieval |
| `src/llm/` | LLM configuration and communication |
| `src/agents/` | Synthesizer and Critic agents |
| `src/verification/` | Conflict detection and resolution |
| `src/ledger/` | Evidence and decision storage |
| `src/answer/` | Main question-answering orchestration |
| `src/evaluation/` | Evaluation and scoring logic |
| `ui/` | Individual Streamlit pages |
| `scripts/` | Testing and execution utilities |
| `tests/` | Unit and integration-oriented automated tests |

## 4.3 Existing LLM Implementation

The original LLM integration used:

- Ollama as the local model runtime.
- The Ollama Python SDK.
- A local Ollama endpoint at `http://localhost:11434`.
- An existing model configuration that referenced `gpt-oss:20b`.

The following areas contained Ollama-related implementation or configuration:

- Python dependencies.
- LLM client.
- Model configuration.
- Synthesizer Agent.
- Critic Agent.
- Answer generation.
- Streamlit UI.
- Health-check scripts.
- Evaluation scripts.
- Automated tests.
- Documentation.

The Day 1 implementation task was to migrate the existing LLM communication layer from Ollama to llama.cpp while preserving the existing TruthGuard workflow.

---

# 5. HARDWARE ANALYSIS

Before downloading a large language model, the development laptop's hardware specifications were checked.

This was necessary because local LLM inference requires sufficient memory and processing resources.

## 5.1 Measured Laptop Specifications

| Component | Measured Specification |
|---|---|
| Operating System | Windows 11 64-bit |
| Processor | AMD Ryzen 7 5700U with Radeon Graphics |
| CPU Cores | 8 cores |
| Logical Processors | 16 |
| Installed RAM | 16 GB |
| Usable RAM | Approximately 13.85 GB |
| RAM in Use at Inspection | Approximately 11.43 GB |
| Free RAM at Inspection | Approximately 2.42 GB |
| GPU | AMD Radeon Integrated Graphics |
| GPU Type | Integrated Vega 8 |
| Shared GPU Memory | Approximately 2 GB |
| Dedicated NVIDIA CUDA GPU | Not available |
| C Drive Free Space | Approximately 1.18 GB |
| E Drive Free Space | Approximately 190.14 GB |

These values represent the measurements taken during the Day 1 hardware inspection. Available RAM and disk space can change depending on running applications.

## 5.2 Why Hardware Analysis Was Important

GPT-OSS 20B is a relatively large language model.

The model's quantized GGUF file is approximately 11.3–12.1 GB, depending on the specific file and quantization.

However, downloading the model file is not the same as having enough memory to run it.

Inference also requires memory for:

- Model weights.
- Context and KV cache.
- Runtime buffers.
- Python application.
- Operating system.
- Other application processes.

Therefore, the available memory must be considered before running the model.

## 5.3 Why GPT-OSS 20B Was Not Run on This Laptop

The laptop has approximately 13.85 GB of usable RAM.

At the time of inspection, only approximately 2.42 GB was free.

The GPT-OSS 20B model weights alone are estimated to occupy around 11.3–12.1 GB.

Additional memory is needed for the runtime, context cache and operating system.

Running the model on this laptop could cause:

- Heavy memory pressure.
- SSD paging.
- Very slow inference.
- Out-of-memory errors.
- Unstable application execution.

Therefore, downloading the full model before confirming hardware compatibility was not considered a good decision.

**Decision:** Keep GPT-OSS 20B as the selected primary model and use a smaller GGUF model for local integration testing.

## 5.4 Why the E Drive Was Selected

The C drive had only around 1.18 GB of free space, whereas the E drive had approximately 190.14 GB free.

Large tools and model files were therefore placed on the E drive.

Project-related locations:

- Project: `E:\PROJECTS\Virtusa-Jatayu`
- llama.cpp: `E:\PROJECTS\Tools\llama.cpp`
- Temporary test model: `E:\PROJECTS\Models\Local-Test`
- GPT-OSS target folder: `E:\PROJECTS\Models\GPT-OSS-20B`

This avoids unnecessarily consuming the limited C drive space.

---

# 6. TECHNOLOGY STACK AND SELECTION

The following technologies are used in the TruthGuard project.

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| GPT-OSS 20B | Selected primary LLM |
| llama.cpp | Local LLM inference runtime |
| GGUF | Model storage format |
| Qwen 2.5 1.5B | Temporary local testing model |
| HTTPX | HTTP communication with llama.cpp |
| Streamlit | Frontend user interface |
| ChromaDB | Vector database |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Embedding model |
| BM25 | Keyword-based retrieval |
| rank-bm25 | BM25 implementation |
| SQLite | Metadata and evidence storage |
| PyMuPDF | PDF text extraction |
| Pydantic | Data validation and structured output |
| Pytest | Automated testing |
| Pandas | Data processing |
| Plotly | Interactive visualizations |

## 6.1 Python

**What it is:** A general-purpose programming language.

**Why it is used:** Python connects all the project components, including document processing, retrieval, agents, verification, database operations and the user interface.

## 6.2 Streamlit

**What it is:** A Python framework for creating interactive web applications.

**Why it is used:** It allows us to build the TruthGuard interface without creating a separate frontend application.

The existing interface is organized into six pages:

1. Dashboard.
2. Document Management.
3. Ask TruthGuard.
4. Evidence Viewer.
5. Conflict Visualization.
6. Evidence Ledger.

## 6.3 ChromaDB

**What it is:** A vector database.

**Why it is used:** It stores document embeddings and helps retrieve passages based on semantic similarity.

For example:

A document contains:

"Employees may retain twelve unused leave days."

A user asks:

"How many unused holidays can an employee carry forward?"

Even though the exact words differ, semantic search can help identify the relevant passage.

## 6.4 Sentence Transformers

**What it is:** A library used to convert text into numerical vectors called embeddings.

**Why it is used:** It helps the system compare the meaning of a question with the meaning of document passages.

The existing project uses:

`all-MiniLM-L6-v2`

## 6.5 BM25

**What it is:** A keyword-based information retrieval algorithm.

**Why it is used:** It identifies documents containing important matching words and terms.

For example, exact values such as:

- 10 days.
- 12 days.
- $45.
- $60.
- Policy v1.
- Policy v2.

BM25 is useful when exact keywords and numbers matter.

## 6.6 Why ChromaDB and BM25 Are Both Used

Semantic search and keyword search solve different problems.

| Semantic Search | Keyword Search |
|---|---|
| Finds similar meaning | Finds matching terms |
| Uses embeddings | Uses token matching and ranking |
| Useful when wording differs | Useful for exact numbers and names |
| Implemented using ChromaDB and embeddings | Implemented using BM25 |

Combining them provides hybrid retrieval.

## 6.7 SQLite

**What it is:** A lightweight relational database.

**Why it is used:** It stores document metadata, extracted information and the Conflict-Aware Evidence Ledger.

It does not require a separate database server for this project.

## 6.8 Pydantic

**What it is:** A Python data validation library.

**Why it is used:** It checks whether generated structured responses follow the expected data format.

For example, an agent may be expected to return:

- An answer.
- A list of claims.
- Evidence references.
- Verification statuses.

Pydantic helps validate these structures before they are passed to the next stage.

## 6.9 HTTPX

**What it is:** A Python HTTP client library.

**Why it is used:** It sends requests from the TruthGuard Python application to the local llama.cpp server.

The application uses HTTP endpoints such as:

- `/health`
- `/v1/models`
- `/v1/chat/completions`

---

# 7. UNDERSTANDING LLM, RUNTIME, GGUF AND QUANTIZATION

These four terms are important to understand because they perform different roles.

## 7.1 What Is an LLM?

LLM stands for Large Language Model.

It is an AI model trained on large amounts of text to understand and generate human language.

Examples include:

- GPT-OSS.
- Qwen.
- Llama.
- Gemma.

In TruthGuard, the selected primary LLM is GPT-OSS 20B.

The model is responsible for understanding retrieved evidence, drafting answers and performing language-based verification.

## 7.2 What Is an Inference Runtime?

An inference runtime is the software that loads a trained model and executes it to generate responses.

In this project, llama.cpp is the inference runtime.

It handles:

- Loading the model.
- Managing model memory.
- Processing input prompts.
- Performing token generation.
- Returning generated responses.

**Important distinction:**

GPT-OSS 20B is the model.

llama.cpp is the software used to run the model.

They are not the same thing.

## 7.3 What Is GGUF?

GGUF stands for GPT-Generated Unified Format.

It is a model file format supported by llama.cpp.

A GGUF file stores information required to load a compatible model, including:

- Model weights.
- Vocabulary information.
- Tokenizer information.
- Model metadata.
- Chat-template information, when provided.

Example:

`qwen2.5-1.5b-instruct-q4_k_m.gguf`

The `.gguf` extension indicates that the file is in GGUF format.

## 7.4 What Is Quantization?

Quantization is a technique used to reduce the memory required to store and run a model.

Model weights may originally use higher-precision numerical formats.

Quantization stores the weights in lower-precision representations.

Examples:

- Q4_K_M.
- MXFP4.

The advantage is reduced memory consumption.

However, quantization can introduce quality trade-offs depending on the model, quantization method and task.

## 7.5 What Is Q4_K_M?

Q4_K_M is a GGUF quantization type used by llama.cpp-compatible models.

It reduces the memory footprint of a model compared with higher-precision representations.

The temporary Qwen model used on Day 1 is stored in Q4_K_M format.

## 7.6 What Is MXFP4?

MXFP4 is a 4-bit floating-point format.

GPT-OSS 20B has an MXFP4 model distribution.

The exact model file and runtime build must be compatible for successful inference.

## 7.7 How These Technologies Work Together

The relationship is:

1. GPT-OSS 20B is the selected AI model.
2. The model is stored in a compatible GGUF file.
3. llama.cpp loads that GGUF file.
4. llama.cpp manages the inference process.
5. Python communicates with llama.cpp through HTTPX.
6. TruthGuard receives the generated response.
7. Pydantic validates structured outputs before further processing.

---

# 8. WHY WE SELECTED LLAMA.CPP INSTEAD OF OLLAMA

## 8.1 Previous Approach: Ollama

The existing project initially used Ollama.

Ollama is a tool for running and managing language models locally.

The previous integration used:

- Ollama runtime.
- Ollama Python SDK.
- Ollama local service.
- Local endpoint `http://localhost:11434`.

## 8.2 Selected Approach: llama.cpp

We selected llama.cpp as the local inference runtime.

llama.cpp is an open-source inference engine implemented primarily in C and C++.

It supports compatible GGUF model files and provides a local HTTP server.

## 8.3 Why We Chose llama.cpp

The main reasons were:

1. **Direct GGUF model loading:** We can specify the model file path directly.
2. **Control over model execution:** We can configure context size, CPU threads and GPU offloading.
3. **Local HTTP server:** It provides an OpenAI-compatible API interface.
4. **No Ollama dependency:** We can remove the previous Ollama SDK and client implementation.
5. **Portable Windows binaries:** The runtime can be extracted into a dedicated tools folder.
6. **Direct control over storage:** Model files can be kept on the E drive.
7. **Suitable for our selected architecture:** The Python application can communicate with the runtime through HTTPX.

## 8.4 Ollama vs llama.cpp

| Comparison | Ollama | llama.cpp |
|---|---|---|
| Main purpose | Local model management and inference | Local model inference |
| Runtime approach | Ollama service | llama.cpp executable/server |
| Model management | Built-in model management | Direct model-file selection |
| GGUF support | Supported through Ollama's model system | Native GGUF workflow |
| API | Ollama API | OpenAI-compatible server API |
| Python communication | Ollama SDK or HTTP | HTTPX or compatible clients |
| Runtime control | Ollama configuration | Direct runtime parameters |
| Model path control | Managed model storage | Direct file path |
| Local execution | Supported | Supported |

Neither tool is universally better.

We selected llama.cpp because its direct GGUF loading, runtime controls and HTTP interface fit the implementation approach chosen for TruthGuard.

---

# 9. GPT-OSS 20B AND QWEN 2.5 1.5B

## 9.1 Primary Selected Model: GPT-OSS 20B

**Model Name:** GPT-OSS 20B  
**Model Identifier:** `openai/gpt-oss-20b`  
**Model Type:** Open-weight Mixture-of-Experts language model  
**Total Parameters:** Approximately 21 billion  
**Active Parameters per Token:** Approximately 3.6 billion  
**Model Format Planned:** MXFP4 GGUF  
**Target Folder:** `E:\PROJECTS\Models\GPT-OSS-20B\`

### Why GPT-OSS 20B Was Selected

The project requires a model that can support:

- Understanding long and complex document evidence.
- Generating structured answers.
- Extracting individual claims.
- Comparing conflicting statements.
- Following adversarial verification instructions.
- Returning structured information for downstream validation.

GPT-OSS 20B was selected as the intended primary model for these tasks.

It is an open-weight model released under the Apache 2.0 license.

However, its actual accuracy, reasoning quality and latency within TruthGuard must be measured through project-specific evaluation.

### Current Status

- Selected as the primary model.
- Configured as the intended primary model in the project configuration.
- Target model folder prepared.
- Model has not yet been downloaded.
- Live inference has not yet been tested on the development laptop.

## 9.2 Temporary Testing Model: Qwen 2.5 1.5B Instruct

**Model Name:** Qwen 2.5 1.5B Instruct  
**Quantization:** Q4_K_M  
**Model File:** `qwen2.5-1.5b-instruct-q4_k_m.gguf`  
**Approximate Size:** 1.07 GB  
**Location:** `E:\PROJECTS\Models\Local-Test\`

### Why Qwen Was Used

The development laptop does not have enough available memory to reliably run GPT-OSS 20B with the required application overhead.

Instead of stopping the development process, we selected a smaller model for local testing.

Qwen 2.5 1.5B allows us to test:

- llama.cpp installation.
- GGUF model loading.
- Local HTTP communication.
- Basic text generation.
- Structured JSON responses.
- Pydantic validation.
- Synthesizer and Critic integration.
- TruthGuard question-answering workflow.
- Deterministic conflict resolution.
- SQLite Evidence Ledger persistence.

### Important Model Distinction

| Item | GPT-OSS 20B | Qwen 2.5 1.5B |
|---|---|---|
| Role | Primary selected model | Temporary testing model |
| Downloaded on this laptop | No | Yes |
| Live inference tested | No | Yes |
| Used for Day 1 live tests | No | Yes |
| Final intended model | Yes | No |

Qwen is not replacing GPT-OSS 20B.

It is being used only to validate the integration while the final model is pending.

---

# 10. TRUTHGUARD SYSTEM ARCHITECTURE

TruthGuard combines document processing, hybrid retrieval, AI agents, deterministic verification and evidence storage.

## 10.1 Main Architecture Components

1. User Interface.
2. Document Ingestion.
3. Document Extraction and Preprocessing.
4. Hybrid Retrieval.
5. Retriever Agent.
6. Synthesizer Agent.
7. Critic / Adversary Agent.
8. Deterministic Resolution Engine.
9. Conflict-Aware Evidence Ledger.
10. Final Answer Generation.

## 10.2 Architecture Diagram

```mermaid
flowchart TD
    A[User] --> B[Streamlit Interface]
    B --> C[Document Ingestion]
    C --> D[Text Extraction and Cleaning]
    D --> E[Chunking and Metadata]
    E --> F[SQLite Document Storage]
    E --> G[ChromaDB Vector Store]
    E --> H[BM25 Keyword Index]

    I[User Question] --> J[Retriever Agent]
    G --> J
    H --> J
    F --> J

    J --> K[Synthesizer Agent]
    K --> L[Critic / Adversary Agent]
    J --> L

    K --> M[llama.cpp Local Server]
    L --> M

    L --> N[Deterministic Resolution Engine]
    N --> O[Conflict-Aware Evidence Ledger]
    N --> P[Final Answer with Citations]
    P --> B
```

## 10.3 Why We Use Multiple Stages

Each stage has a separate responsibility.

Document ingestion prepares the data.

Retrieval finds relevant evidence.

The Synthesizer creates a candidate answer.

The Critic challenges the answer.

The Resolution Engine applies deterministic rules.

The Evidence Ledger stores the decisions.

This separation makes the system easier to inspect, test and improve.

---

# 11. HOW TRUTHGUARD WORKS – COMPLETE WORKFLOW

The following describes the intended question-answering workflow.

## Step 1: Document Upload

The user uploads PDF or TXT documents through the Streamlit interface.

The system validates the uploaded files before processing them.

## Step 2: Text Extraction

PyMuPDF is used to extract text from PDF documents.

TXT documents are read as text.

The extracted text is passed to the preprocessing stage.

## Step 3: Text Cleaning

The extracted content is cleaned and normalized.

This helps remove unnecessary formatting and prepares the content for indexing.

## Step 4: Document Chunking

Large documents are divided into smaller text sections called chunks.

Why is chunking needed?

A large document may contain hundreds of paragraphs. Searching the entire document at once is less useful than retrieving the specific sections related to a question.

Chunking helps the system retrieve relevant portions of a document.

## Step 5: Metadata Extraction

The system works with document information such as:

- Document type.
- Version.
- Publication date.
- Effective date.
- Authority level.
- Applicability.
- Supersedes relationship.

This information is important when comparing different document versions.

## Step 6: Embedding Generation

Sentence Transformers converts text chunks into numerical vectors called embeddings.

These embeddings represent the semantic meaning of the text.

## Step 7: Hybrid Indexing

The system uses two retrieval approaches:

- ChromaDB for semantic search.
- BM25 for keyword search.

The results are combined to identify relevant evidence.

## Step 8: Retriever Agent

The Retriever Agent gathers relevant passages from the indexed documents.

It also uses document metadata to provide context for later stages.

## Step 9: Synthesizer Agent

The Synthesizer Agent receives the question and retrieved evidence.

It generates:

- A preliminary answer.
- Individual claims.
- Evidence references.
- Structured output.

This answer is only a candidate answer. It is not automatically accepted as the final answer.

## Step 10: Critic / Adversary Agent

The Critic checks the Synthesizer's candidate answer.

It looks for:

- Unsupported claims.
- Contradictory information.
- Outdated information.
- Conflicting numerical values.
- Incorrect document references.
- Superseded policies.

It returns a structured verification report.

## Step 11: Deterministic Resolution Engine

The Resolution Engine applies rule-based checks.

It evaluates:

- Explicit supersession.
- Source authority.
- Applicability.
- Relevant dates.
- Evidence support.
- Conflicting values.

The engine determines whether the answer can be resolved.

Possible outcomes:

- RESOLVED.
- UNRESOLVED.

## Step 12: Evidence Ledger

The decision is stored in SQLite.

The ledger records information such as:

- User question.
- Candidate answer.
- Final answer.
- Claims.
- Evidence references.
- Source decisions.
- Reason codes.

## Step 13: Final Answer

The system returns the final answer through Streamlit.

The output includes the answer, citations and relevant conflict information.

If the evidence is insufficient, the system should communicate that the conflict remains unresolved.

---

# 12. MULTI-AGENT SYSTEM EXPLANATION

## 12.1 What Is an AI Agent?

An AI agent is a software component designed to perform a particular task using instructions, inputs and outputs.

In TruthGuard, different agents have different responsibilities.

## 12.2 Retriever Agent

**Purpose:** Find relevant information from the document collection.

It uses hybrid retrieval to identify useful evidence.

It does not decide which conflicting policy is ultimately correct.

## 12.3 Synthesizer Agent

**Purpose:** Prepare an initial answer from the retrieved evidence.

It identifies claims and connects them to supporting passages.

Its output is a draft and must be verified.

## 12.4 Critic / Adversary Agent

**Purpose:** Challenge the candidate answer.

The Critic checks whether each claim is properly supported.

It attempts to identify errors rather than simply agreeing with the Synthesizer.

Examples:

- Does the answer contain a number that is not supported by the evidence?
- Is an older policy being used?
- Does another document contradict the answer?
- Is the cited document actually relevant?
- Is there enough information to provide a reliable answer?

## 12.5 Deterministic Resolution Engine

This is a rule-based Python component.

It applies explicit precedence rules instead of allowing the LLM to make the final decision based only on generated text.

For example, if a newer authoritative policy explicitly supersedes an older policy, the engine can use that relationship when resolving the conflict.

If two equally authoritative applicable documents disagree and no precedence rule resolves the conflict, the result should remain UNRESOLVED.

## 12.6 Why Separate the Agents?

The Synthesizer creates the candidate answer.

The Critic examines the candidate answer.

The Resolution Engine applies the final deterministic rules.

This reduces dependence on a single generation step and makes the decision process more traceable.

---

# 13. CONFLICT DETECTION AND RESOLUTION

## 13.1 Important Verification Statuses

| Status | Meaning |
|---|---|
| SUPPORTED | The claim is supported by available evidence |
| SUPERSEDED | The source has been replaced by a newer explicitly superseding source |
| CONTRADICTED | The claim or source conflicts with other relevant evidence |
| UNSUPPORTED | There is insufficient evidence to support the claim |
| UNCERTAIN | The verification result is uncertain |
| UNRESOLVED | The conflict cannot be reliably resolved |

## 13.2 Why Newest Document Does Not Always Win

A document published later is not automatically more authoritative.

For example:

- A January policy may be an official policy.
- A February FAQ may contain informal guidance.
- A March revision may explicitly supersede the January policy.

The system must consider the document's authority, applicability and explicit supersession relationships.

It should not simply select the document with the latest date.

## 13.3 Example: Resolved Conflict

| Source | Value | Result |
|---|---|---|
| HR Policy v1 | 10 days | SUPERSEDED |
| HR FAQ | 15 days | CONTRADICTED |
| HR Policy Revision v2 | 12 days | Selected source |

Final answer:

Employees can carry forward 12 leave days.

Status: RESOLVED.

## 13.4 Example: Unresolved Conflict

| Source | Value |
|---|---|
| Travel Policy A | $60 per day |
| Travel Policy B | $45 per day |

Assume both documents are equally authoritative and applicable, and neither explicitly supersedes the other.

Final answer:

The travel meal allowance cannot be determined reliably because the available policies contain conflicting values.

Status: UNRESOLVED.

---

# 14. IMPLEMENTATION WORK COMPLETED ON DAY 1

The main development activity on Day 1 was migrating the existing LLM integration from Ollama to llama.cpp and validating the new integration using a smaller local GGUF model.

## 14.1 Repository Inspection

- Inspected the existing project structure.
- Reviewed the existing LLM implementation.
- Identified Ollama dependencies and references.
- Reviewed the existing Synthesizer and Critic integrations.
- Reviewed the model configuration.
- Reviewed the testing and evaluation scripts.

## 14.2 Hardware Inspection

- Checked Windows version.
- Checked CPU specifications.
- Checked available RAM.
- Checked GPU specifications.
- Checked free disk space on C and E drives.
- Evaluated the practical limitations of running GPT-OSS 20B locally.

## 14.3 Runtime Selection

- Compared the existing Ollama integration with the planned llama.cpp integration.
- Selected llama.cpp for direct GGUF model loading.
- Chose a portable Windows CPU build.
- Prepared a dedicated tools directory on E.

## 14.4 llama.cpp Installation

Installed the Windows CPU build:

`b12858`

Installation directory:

`E:\PROJECTS\Tools\llama.cpp\`

Executable:

`E:\PROJECTS\Tools\llama.cpp\llama-server.exe`

The installation was verified using:

`llama-server.exe --version`

Reported build information:

- Version: 1.1.0-dev.
- Build: 12858.
- Platform: Windows x86_64.
- Compiler: Clang 22.1.8.

## 14.5 Qwen Model Download

Downloaded the temporary Qwen model:

`qwen2.5-1.5b-instruct-q4_k_m.gguf`

Stored at:

`E:\PROJECTS\Models\Local-Test\`

Approximate file size:

1.07 GB.

The model file was checked as a GGUF file.

## 14.6 LLM Client Migration

The existing Ollama client was replaced with a new llama.cpp HTTP client.

Created:

`src/llm/llama_client.py`

The client uses HTTPX to communicate with the local server.

It supports:

- Health checks.
- Model listing.
- Chat completion requests.
- Structured output handling.
- JSON schema support with a JSON object fallback.
- Pydantic response validation.
- Timeouts.
- Retry handling.
- Connection error handling.

## 14.7 Model Configuration Update

Updated:

`src/llm/model_config.py`

The configuration was changed to use the llama.cpp server URL:

`http://127.0.0.1:8080`

The selected primary model remains:

`openai/gpt-oss-20b`

The configuration also supports the local testing workflow.

## 14.8 Agent Integration Update

Updated the existing agent integrations to use the new llama.cpp client.

Modified:

- `src/agents/synthesizer.py`
- `src/agents/critic.py`

The agents now use the new client abstraction instead of the previous Ollama client.

## 14.9 Answer Generation Update

Updated:

`src/answer/answer_generator.py`

The main TruthGuard orchestration was updated to use the llama.cpp client.

## 14.10 Streamlit Integration Update

Updated the existing UI integration to use the new local LLM health-check mechanism.

Modified:

- `ui/state.py`
- `ui/chat_page.py`
- `app.py`

The UI was updated to show the llama.cpp connection status and relevant error messages.

## 14.11 Script Updates

Updated:

- `scripts/check_llm.py`
- `scripts/run_evaluation.py`

Created:

- `scripts/test_live_llama.py`

The new live integration script checks the local server and executes sample TruthGuard workflows.

## 14.12 Dependency Update

Updated the Python dependencies.

The Ollama Python dependency was removed from the new implementation.

HTTPX was added for communication with the local llama.cpp server.

## 14.13 Ollama Removal

The previous Ollama-specific client implementation was removed:

`src/llm/ollama_client.py`

The Ollama package was also uninstalled from the project's virtual environment.

The repository was scanned for remaining Ollama-related references.

## 14.14 Automated Test Updates

The existing tests were updated to use the new HTTPX and llama.cpp client structure.

The automated test suite was executed after the migration.

---

# 15. FILES CREATED, MODIFIED AND REMOVED

## 15.1 Created Files

| File | Purpose |
|---|---|
| `src/llm/llama_client.py` | New llama.cpp HTTP client |
| `scripts/test_live_llama.py` | Live local inference integration test |

## 15.2 Modified Files

| File | Change |
|---|---|
| `src/llm/model_config.py` | Updated model and runtime configuration |
| `src/llm/__init__.py` | Updated LLM client exports |
| `src/agents/synthesizer.py` | Updated LLM client integration |
| `src/agents/critic.py` | Updated LLM client integration |
| `src/answer/answer_generator.py` | Updated answer orchestration |
| `ui/state.py` | Updated LLM status handling |
| `ui/chat_page.py` | Updated local model connection messages |
| `app.py` | Updated application status handling |
| `scripts/check_llm.py` | Updated local server health check |
| `scripts/run_evaluation.py` | Updated evaluation integration |
| `requirements.txt` | Updated dependencies |
| `.env.example` | Updated local LLM configuration |
| `tests/` | Updated relevant LLM integration mocks |
| `README.md` | Updated project setup and architecture information |
| `docs/` | Updated technical documentation |

## 15.3 Removed File

| File | Reason |
|---|---|
| `src/llm/ollama_client.py` | Replaced by the llama.cpp client |

---

# 16. FEATURES AND IMPROVEMENTS

The following implementation improvements were completed or validated during Day 1.

| Feature | Purpose | Day 1 Outcome |
|---|---|---|
| llama.cpp integration | Local model inference | Installed and tested |
| GGUF model loading | Load a compatible model file | Tested using Qwen |
| HTTPX client | Connect Python to local server | Implemented and tested |
| Health check | Check server availability | Passed |
| Model listing | Check the server model endpoint | Tested |
| Structured JSON | Receive structured model responses | Tested |
| Pydantic validation | Validate model output | Tested |
| Error handling | Handle connection and timeout failures | Implemented |
| Synthesizer integration | Generate candidate answers | Tested using Qwen |
| Critic integration | Verify candidate answers | Tested using Qwen |
| Deterministic resolution | Resolve or flag document conflicts | Live workflow tested |
| Evidence Ledger | Save verification results | Persistence tested |
| Ollama removal | Remove old runtime dependency | Completed |
| Automated tests | Verify existing application logic | 51 tests passed |

These results demonstrate the integration and testing work completed. They do not establish GPT-OSS 20B performance or final production readiness.

---

# 17. MODEL LOADING AND INFERENCE PROCESS

This section explains what happens when TruthGuard sends a question to the local language model.

## 17.1 Starting the Model Server

First, llama-server.exe is executed with a selected GGUF model file.

For Day 1 testing, the selected model was Qwen 2.5 1.5B.

The server loads the model and starts listening on:

`http://127.0.0.1:8080`

## 17.2 What Happens During Model Loading?

1. llama-server.exe reads the GGUF model file.
2. Model weights are mapped or loaded into memory.
3. The runtime prepares the context and required buffers.
4. The server initializes the model for inference.
5. The HTTP server starts listening for requests.

The context size controls how much input and conversation context the model can process.

The model's memory requirement is not limited to the GGUF file size.

## 17.3 What Happens When a User Asks a Question?

1. The user enters a question in Streamlit.
2. TruthGuard retrieves relevant document passages.
3. The Synthesizer creates a prompt using the question and evidence.
4. Python sends an HTTP request through HTTPX.
5. llama-server receives the request.
6. The loaded model processes the input tokens.
7. The model generates output tokens.
8. The server returns the completion response.
9. The application extracts and validates the generated output.
10. The Critic performs its verification process.
11. The Resolution Engine applies deterministic rules.
12. The final result is returned to the UI.

## 17.4 What Is Token Generation?

Language models generate text as a sequence of tokens.

A token may represent:

- A word.
- Part of a word.
- Punctuation.
- A special symbol.

The model predicts the next token based on the input and previously generated tokens.

This process continues until the response is complete or a generation limit is reached.

## 17.5 Why Structured JSON Is Used

TruthGuard agents need predictable output fields.

For example, the Synthesizer may need to return:

- Candidate answer.
- Claims.
- Supporting evidence.

The Critic may need to return:

- Claim status.
- Contradiction information.
- Verification explanation.

Structured JSON makes it easier for Python to process these outputs.

Pydantic validates the returned information before the application continues.

---

# 18. COMMANDS USED

All commands below are Windows PowerShell commands.

## 18.1 Start llama.cpp with Qwen 2.5 1.5B

Open the first PowerShell terminal and run:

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

Explanation:

| Parameter | Purpose |
|---|---|
| `-m` | Specifies the GGUF model file |
| `--host` | Specifies the server host |
| `--port` | Specifies the server port |
| `--ctx-size` | Sets the context size |
| `--threads` | Sets the CPU thread count |
| `-ngl 0` | Disables GPU layer offloading |
| `--jinja` | Enables the model chat-template handling |

Keep this terminal running while using TruthGuard.

## 18.2 Check Local LLM Connectivity

Open a second PowerShell terminal inside the project directory.

```powershell
.venv\Scripts\python.exe scripts\check_llm.py
```

Purpose:

- Check whether the local server is reachable.
- Check model availability.
- Test structured output.

## 18.3 Run Live Integration Test

```powershell
.venv\Scripts\python.exe scripts\test_live_llama.py
```

Purpose:

- Test basic generation.
- Test document indexing.
- Test Synthesizer and Critic execution.
- Test conflict resolution.
- Test Evidence Ledger persistence.

## 18.4 Run Automated Tests

```powershell
.venv\Scripts\python.exe -m pytest tests\ -v
```

## 18.5 Start the Streamlit Application

```powershell
.venv\Scripts\streamlit.exe run app.py
```

Open the application in the browser:

`http://localhost:8501`

## 18.6 Future GPT-OSS 20B Server Command

The following is a target-host command only. It was not executed or verified on the Day 1 development laptop.

```powershell
& "E:\PROJECTS\Tools\llama.cpp\llama-server.exe" `
  -m "E:\PROJECTS\Models\GPT-OSS-20B\gpt-oss-20b-mxfp4.gguf" `
  --alias "openai/gpt-oss-20b" `
  --host 127.0.0.1 `
  --port 8080 `
  --ctx-size 4096 `
  --jinja
```

This command should only be used after:

1. Obtaining a compatible GPT-OSS 20B GGUF file.
2. Checking the target machine's available memory.
3. Confirming that the installed llama.cpp build supports the required model architecture and format.
4. Confirming that the server starts successfully.
5. Confirming that the application requests the model identifier exposed by the server.

---

# 19. TESTING AND RESULTS

Day 1 included both automated tests and live local model integration tests.

These are different types of testing and should be reported separately.

## 19.1 llama.cpp Version Verification

Command:

```powershell
llama-server.exe --version
```

Observed result:

- Version: 1.1.0-dev.
- Build: 12858.
- Windows x86_64 CPU build.

Result: PASS.

## 19.2 Server Connectivity Test

Script:

`scripts/check_llm.py`

Observed results:

- Local server reachable.
- Model endpoint accessible.
- Structured response returned.
- Basic generation returned `READY`.

Result: PASS.

## 19.3 Live Integration Test

Script:

`scripts/test_live_llama.py`

The live test used:

- llama.cpp.
- Qwen 2.5 1.5B Instruct.
- Local CPU inference.
- Five synthetic HR and Travel documents.
- SQLite.
- ChromaDB.
- BM25.

### Test Case 1: Leave Carry-Forward

Question:

"How many leave days can I carry forward?"

Expected result:

The system should identify the explicitly superseding HR Policy Revision v2.

Observed result:

- Final status: RESOLVED.
- Answer: 12 leave days.
- Selected source: `HR_Policy_Revision_v2.txt`.
- Older policy: SUPERSEDED.
- Conflicting FAQ: CONTRADICTED.

Observed execution time:

Approximately 70.27 seconds.

Result: PASS.

### Test Case 2: Domestic Travel Meal Allowance

Question:

"What is the domestic business travel meal allowance?"

Available evidence:

- Travel Policy A: $60.
- Travel Policy B: $45.

Expected result:

The system should not guess when the conflict cannot be resolved.

Observed result:

- Final status: UNRESOLVED.
- Conflict detected: Yes.
- Conflicting values: $60 and $45.
- Reason codes included UNRESOLVED and CONTRADICTED.

Observed execution time:

Approximately 37.08 seconds.

Result: PASS.

### Test Case 3: Evidence Ledger Persistence

The live integration test saved two verification records in a temporary SQLite database.

Result: PASS.

## 19.4 Automated Test Suite

Command:

```powershell
.venv\Scripts\python.exe -m pytest tests\ -v
```

Observed result:

**51 passed in 24.39 seconds.**

The tests covered nine test files:

1. `test_llm.py`
2. `test_ingestion.py`
3. `test_retrieval.py`
4. `test_synthesizer.py`
5. `test_critic.py`
6. `test_resolution.py`
7. `test_ledger.py`
8. `test_ui_smoke.py`
9. `test_end_to_end.py`

### Important Testing Distinction

The 51 automated tests used mocked LLM responses, offline deterministic embedding components and a stubbed Streamlit module.

They validate application logic and expected behavior without requiring every test to execute a real language model.

The separate live integration script used the actual local llama.cpp server and Qwen model.

Therefore:

- 51 automated tests passed.
- Live Qwen integration tests passed for the two reported scenarios.
- GPT-OSS 20B has not yet been tested.
- The automated test result does not prove GPT-OSS 20B accuracy.

---

# 20. PERFORMANCE OBSERVATIONS

The live Qwen integration tests produced the following observations.

| Test | Observed Time |
|---|---:|
| Leave carry-forward | Approximately 70.27 seconds |
| Travel meal allowance | Approximately 37.08 seconds |

These are single-run observations on the Day 1 laptop.

They are not formal performance benchmarks.

The timings may include model loading, embedding initialization, retrieval, generation and other pipeline operations.

The results show that the current CPU-only testing setup works, but it is not appropriate to describe it as fast inference.

## 20.1 Performance Metrics to Measure Later

Once GPT-OSS 20B is available on suitable hardware, the following metrics should be evaluated:

| Metric | Meaning |
|---|---|
| Accuracy | How often the system produces correct answers |
| Precision | How many identified positive results are actually correct |
| Recall | How many relevant conflicts are successfully detected |
| F1 Score | Balance between precision and recall |
| Latency | Time required to generate an answer |
| P95 Latency | Time within which 95% of requests complete |
| P99 Latency | Time within which 99% of requests complete |
| Throughput | Number of requests processed over a period |
| Consistency | Whether repeated runs produce consistent results |
| Citation Accuracy | Whether cited evidence actually supports the answer |
| Conflict Detection Rate | Ability to identify contradictory information |
| Unresolved Accuracy | Ability to avoid guessing when evidence is insufficient |

No final GPT-OSS 20B performance figures have been established on Day 1.

---

# 21. LIMITATIONS AND CHALLENGES

## 21.1 GPT-OSS 20B Hardware Limitation

The development laptop has 13.85 GB usable RAM.

The selected GPT-OSS 20B GGUF file is estimated to require around 11.3–12.1 GB for model weights alone.

Additional memory is required for inference.

Therefore, the model was not downloaded or live-tested on this laptop.

## 21.2 Temporary Model Limitation

Qwen 2.5 1.5B was used for integration testing.

A smaller model may produce less reliable reasoning or structured responses than the intended primary model.

Its successful integration test does not establish the accuracy of GPT-OSS 20B.

## 21.3 CPU-Only Inference

The development laptop uses integrated AMD Radeon graphics and does not have a dedicated CUDA GPU.

CPU-only execution was selected for the Day 1 test setup.

This may result in longer inference times.

## 21.4 Performance

The live Qwen test took approximately 70 seconds for one question and 37 seconds for another.

Further optimization and benchmarking are required.

## 21.5 Model Compatibility

The target GPT-OSS 20B GGUF file must be compatible with the installed llama.cpp build.

The server's model identifier must also match the identifier used by the Python client.

This should be checked when GPT-OSS is first loaded.

## 21.6 Further Evaluation

The current tests validate the integration and existing application logic.

More extensive evaluation is still needed for:

- Multiple conflicting document types.
- Complex supersession relationships.
- Missing metadata.
- Different authority levels.
- Applicability conditions.
- Unsupported claims.
- Repeated-question consistency.
- Larger document collections.

---

# 22. PENDING WORK

The following tasks remain pending after Day 1.

1. Obtain access to suitable hardware for GPT-OSS 20B inference.
2. Download the compatible GPT-OSS 20B GGUF model when hardware is available.
3. Start GPT-OSS using llama.cpp.
4. Verify the server's model identifier.
5. Check Python client compatibility with the loaded model.
6. Run the health-check script against GPT-OSS.
7. Run the live TruthGuard integration test against GPT-OSS.
8. Execute the evaluation script using GPT-OSS.
9. Record accuracy, latency, consistency and citation metrics.
10. Test more complex document conflict scenarios.
11. Review the Streamlit interface and complete end-to-end demonstration testing.
12. Update technical documentation with measured GPT-OSS results.

---

# 23. DAY 2 PLAN

The planned work for Day 2 is:

| No. | Task | Objective |
|---|---|---|
| 1 | Review Day 1 changes | Confirm the llama.cpp integration |
| 2 | Verify model configuration | Ensure model names and server settings match |
| 3 | Review live testing | Check Qwen integration results |
| 4 | Inspect the UI | Verify all existing Streamlit pages |
| 5 | Review document ingestion | Test PDF and TXT processing |
| 6 | Test retrieval | Check semantic and keyword search |
| 7 | Test conflict scenarios | Add more contradiction and supersession cases |
| 8 | Review Evidence Ledger | Confirm saved decisions and evidence |
| 9 | Improve performance | Investigate slow CPU inference |
| 10 | Prepare GPT-OSS deployment | Identify a suitable execution environment |

**Note:** GPT-OSS 20B execution depends on obtaining suitable hardware. The project should continue with the verified local testing model until that requirement is met.

---

# 24. DAY 1 FINAL SUMMARY

## 24.1 What Was Accomplished?

Day 1 focused on understanding the existing TruthGuard project, inspecting hardware, selecting a suitable local inference runtime and migrating the existing LLM integration from Ollama to llama.cpp.

A temporary Qwen 2.5 1.5B GGUF model was used to validate the new local inference workflow.

The live tests demonstrated:

- Local llama.cpp server connectivity.
- Basic text generation.
- Structured JSON response handling.
- Synthesizer and Critic integration.
- Leave-policy conflict resolution.
- Unresolved travel-policy conflict detection.
- SQLite Evidence Ledger persistence.

The automated test suite also completed successfully with 51 passing tests.

## 24.2 Day 1 Completion Status

| Work Item | Status |
|---|---|
| Existing repository inspection | Completed |
| Hardware analysis | Completed |
| llama.cpp installation | Completed |
| Qwen GGUF download | Completed |
| llama.cpp server verification | Completed |
| LLM client migration | Completed |
| Ollama client removal | Completed |
| Agent integration update | Completed |
| Streamlit integration update | Completed |
| Automated test migration | Completed |
| Automated tests | 51 passed |
| Live Qwen integration | Passed for reported test cases |
| GPT-OSS 20B download | Pending |
| GPT-OSS 20B live testing | Pending |
| GPT-OSS performance benchmarking | Pending |

## 24.3 Important Outcome

The main achievement of Day 1 was not proving the final GPT-OSS 20B model's performance.

The main achievement was successfully migrating the existing TruthGuard application to a llama.cpp-based local inference architecture and validating the integration using a smaller local GGUF model.

GPT-OSS 20B remains the selected primary model.

Qwen 2.5 1.5B remains the temporary testing model.

---

# 25. IMPORTANT TECHNICAL TERMS

| Term | Simple Explanation |
|---|---|
| AI | Artificial Intelligence |
| LLM | Large Language Model |
| RAG | Retrieval-Augmented Generation |
| Agent | A software component designed to perform a particular task |
| Multi-Agent System | A system where multiple agents perform different responsibilities |
| Inference | Running a trained model to generate an output |
| Runtime | Software that loads and executes a model |
| llama.cpp | Local LLM inference runtime |
| GGUF | Model file format supported by llama.cpp |
| Quantization | Reducing model weight precision to reduce memory usage |
| Q4_K_M | A 4-bit GGUF quantization type |
| MXFP4 | A 4-bit floating-point representation |
| Embedding | Numerical representation of text |
| Vector Database | Database designed to store and search vectors |
| ChromaDB | Vector database used in this project |
| BM25 | Keyword-based retrieval algorithm |
| Hybrid Retrieval | Combining semantic and keyword search |
| Synthesizer | Agent that creates the initial answer |
| Critic | Agent that challenges and verifies the initial answer |
| Deterministic Rules | Rules that produce repeatable decisions from the same inputs |
| Supersession | When a new document explicitly replaces an older document |
| Contradiction | When two sources contain conflicting information |
| Evidence Ledger | Persistent record of verification decisions |
| SQLite | Lightweight relational database |
| HTTP | Communication protocol used by the local application and server |
| HTTPX | Python library for HTTP requests |
| JSON | Structured data format |
| Pydantic | Python data validation library |
| Context Window | Amount of input and conversation context a model can process |
| Token | A unit of text processed or generated by a language model |
| Latency | Time taken to complete a request |
| Streamlit | Python framework used for the application interface |

---

# 26. REFERENCES

## Project Repository

https://github.com/bhavadharani216/Virtusa-Jatayu

## Project Development Log

`DAY_01_DEVELOPMENT_LOG.md`

## Runtime

llama.cpp:

https://github.com/ggml-org/llama.cpp

## Primary Model

GPT-OSS:

https://huggingface.co/ggml-org/gpt-oss-20b-GGUF

## Temporary Testing Model

Qwen 2.5 1.5B Instruct GGUF:

https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF

## Python Libraries

- Python: https://www.python.org/
- Streamlit: https://streamlit.io/
- ChromaDB: https://www.trychroma.com/
- Sentence Transformers: https://www.sbert.net/
- Pydantic: https://docs.pydantic.dev/
- HTTPX: https://www.python-httpx.org/
- Pytest: https://docs.pytest.org/
- PyMuPDF: https://pymupdf.readthedocs.io/

---

**END OF DAY 01 DEVELOPMENT LOG**

**Project:** TruthGuard  
**Competition:** Virtusa Jatayu Season 6 – Stage 2  
**Date:** 30 November 2026  
**Next Development Day:** Day 02
