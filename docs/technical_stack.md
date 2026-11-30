# TruthGuard – Technical Stack & Component Guide

This document explains each technology used in TruthGuard in plain English, how components talk to one another, hardware/installation needs, and licensing/cost considerations.

---

## 1. Selected Stack Overview

| Component | Technology | Why It Was Chosen | How It Communicates |
|---|---|---|---|
| **Language** | Python 3.12 | Standard ecosystem for AI, NLP, PyMuPDF, Pydantic, and Streamlit | In-process Python modules |
| **Primary LLM** | OpenAI GPT-OSS 20B (`openai/gpt-oss-20b`) | Open-weight Apache 2.0 20B MoE model supporting local structured reasoning | Served via `llama-server.exe` HTTP API |
| **LLM Runtime** | `llama.cpp` (`b12858`, Windows x64) | Standalone C++ engine with native `gpt-oss` MXFP4 support and OpenAI-compatible HTTP server | Local HTTP/JSON on `http://127.0.0.1:8080` (`LLAMA_SERVER_URL`) |
| **HTTP Client** | `httpx` | Lightweight sync/async HTTP client talking directly to `llama-server.exe` with zero API keys | Called by `src/llm/llama_client.py` |
| **Frontend UI** | Streamlit + Plotly + Pandas | Rapid 6-page interactive Python web UI without React build overhead | Direct calls to `TruthGuardService` |
| **PDF Extraction** | PyMuPDF (`pymupdf`) | Fast, accurate page-by-page PDF text extraction | Called by `src/ingestion/pdf_extractor.py` |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) | Lightweight 384-dim semantic vectors running quickly on CPU | Called by `src/retrieval/embeddings.py` |
| **Vector Database** | ChromaDB | Embedded persistent vector store needing zero external DB server | Local disk (`data/chroma_db/`) |
| **Keyword Search** | `rank-bm25` (`BM25Okapi`) | Catches exact numbers (`10`, `12`, `$45`), versions (`v1`, `v2`), and policy IDs | In-memory index synced from SQLite |
| **Validation** | Pydantic v2 | Strict typed schemas across agents, APIs, and JSON outputs | Used across all `src/` modules |
| **Database / Ledger** | SQLite (`sqlite3`) | Built into Python; atomic transactions for metadata and Evidence Ledger | Local file (`data/truthguard.db`) |
| **Testing & Metrics** | `pytest` & `psutil` | Automated regression tests and RAM/CPU measurement during evaluation | CLI (`pytest`, `run_evaluation.py`) |

---

## 2. How Key Technologies Work Together

1. **Why `llama.cpp` Instead of External APIs or Extra Daemons?**
   - `llama-server.exe` runs directly as a local binary from `E:\PROJECTS\Tools\llama.cpp\` without background system services, Docker, cloud accounts, or paid API keys (₹0 budget).
   - It exposes `/health`, `/v1/models`, and `/v1/chat/completions`, enabling clean local HTTP integration via `httpx`.
2. **Why Hybrid Search (ChromaDB + BM25)?**
   - *Semantic Search (ChromaDB + Sentence Transformers)* understands meaning (*"carry forward"* matches *"roll over"*).
   - *Keyword Search (BM25)* catches exact tokens like `12`, `$60`, `v2`, and `HR_Policy_v1`.
   - `RetrieverAgent` fuses both (`0.6 * semantic + 0.4 * normalized_bm25`) and applies a `0.35 * best_score` relative cutoff.
3. **Why Pydantic + Fallback Logic for `llama-server`?**
   - `LlamaCppClient.generate_structured()` requests `response_format={"type": "json_schema", ...}` and automatically falls back to `{"type": "json_object"}` if a smaller GGUF rejects strict grammar constraints, then validates and retries via `parse_structured_response()`.

---

## 3. Installation & Hardware Requirements

### Python Environment
- Virtual environment at `E:\PROJECTS\Virtusa-Jatayu\.venv` (Python 3.12.0).
- Dependencies installed via `.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt`.

### `llama.cpp` & Model Hardware Requirements
- **`llama.cpp` Binary:** `E:\PROJECTS\Tools\llama.cpp\llama-server.exe` (`version 1.1.0-dev, build 12858`, Windows x86_64 CPU build).
- **`openai/gpt-oss-20b` GGUF (`MXFP4` / `Q4_K_M`):** ~11.3–12.1 GB file size; requires **~16–24 GB VRAM** or **~24–32 GB system RAM** to hold all 21B MoE expert weights plus a `4096`-token KV cache without SSD swapping.
- **Measured Local Laptop Specs:** `AMD Ryzen 7 5700U` (16 logical cores), `13.85 GB` usable RAM (`2.00 GB` shared by `AMD Radeon(TM) Graphics`), `1.18 GB` free on `C:`, `190.14 GB` free on `E:`.
  - Because `13.85 GB` usable RAM cannot comfortably hold a ~12 GB model + KV cache + Windows + Python simultaneously, a small approved test model (`qwen2.5-1.5b-instruct-q4_k_m.gguf`, `1.07 GB` in `E:\PROJECTS\Models\Local-Test\`) is used for fast local verification while `openai/gpt-oss-20b` remains the primary configured model (`E:\PROJECTS\Models\GPT-OSS-20B\`).

---

## 4. Licensing and Cost Considerations

- **Execution Cost:** ₹0 (100% local execution, zero paid API keys or cloud GPU costs).
- **Permissive OSS Stack:** `llama.cpp` (MIT), `openai/gpt-oss-20b` (Apache 2.0), `httpx` (BSD-3), Streamlit (Apache 2.0), Sentence Transformers (Apache 2.0), ChromaDB (Apache 2.0), `rank-bm25` (Apache 2.0), Pydantic (MIT), SQLite (Public Domain).
- **PyMuPDF Licensing Note:** PyMuPDF uses **AGPL-3.0** (free for OSS/POCs; commercial closed-source distribution in Stage 3+ can purchase an Artifex license or swap `pdf_extractor.py` to `pypdf`).
