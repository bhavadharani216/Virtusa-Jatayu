# TruthGuard – Jatayu Season 6 Presentation & Live Demo Guide

**Format (Per Jatayu Season 6 Stage 2 Guidelines):**
- **20-Minute Project Pitch + Working Model Demo**
- **10-Minute Jury Q&A Session**

---

## 1. 20-Minute Pitch Structure (Recommended Timing)

1. **Minutes 0–3 | Problem Statement & Why Standard RAG Fails**
   - Enterprise teams accumulate overlapping policies, outdated FAQs, and policy revisions.
   - Standard RAG chatbots retrieve top chunks and blend conflicting numbers or pick one silently.
   - Core TruthGuard Principle: **Verify evidence before answering—or explicitly report `UNRESOLVED`.**
2. **Minutes 3–7 | Multi-Agent & Deterministic Architecture**
   - Walk through the 4 agents + Ledger:
     - **Retriever Agent** (ChromaDB semantic + BM25 lexical + metadata).
     - **Synthesizer Agent** (`openai/gpt-oss-20b` via `llama.cpp` draft + atomic claim extraction).
     - **Critic / Adversary Agent** (`openai/gpt-oss-20b` via `llama.cpp` contradiction, staleness & unsupported-claim audit).
     - **Resolution Engine** (deterministic Python rules for authority, explicit supersession, applicability, dates).
     - **Conflict-Aware Evidence Ledger** (SQLite audit trail with `SUPPORTED`, `SUPERSEDED`, `CONTRADICTED`, `UNSUPPORTED`, `UNRESOLVED`).
3. **Minutes 7–15 | Live Working Demonstration (8 Proof Points)**
   - Follow the exact demo script in Section 2 below.
4. **Minutes 15–18 | Security, Testing & Evaluation Readiness**
   - Prompt-injection XML-tag isolation, upload validation, unbacked-claim downgrade guardrail.
   - 51 automated tests covering all 12 failure/conflict scenarios + `TruthGuardEvaluator`.
5. **Minutes 18–20 | Stage 3 Industrialization Roadmap & Conclusion**
   - GPU/server deployment, SSO/RBAC, SharePoint/Confluence connectors, scanned-PDF OCR.

---

## 2. Step-by-Step Live Demo Script (Proving All 8 Requirements)

Start the local `llama.cpp` server first, then launch the app:
```powershell
# Terminal 1: Start llama-server (use GPT-OSS-20B on >=16-32 GB host, or Local-Test GGUF on 13.85 GB laptop)
& "E:\PROJECTS\Tools\llama.cpp\llama-server.exe" -m "E:\PROJECTS\Models\Local-Test\qwen2.5-1.5b-instruct-q4_k_m.gguf" --host 127.0.0.1 --port 8080 --ctx-size 4096 --threads 8 -ngl 0 --jinja

# Terminal 2: Launch TruthGuard UI
.venv\Scripts\streamlit.exe run app.py
```

1. **Dashboard (`1. Dashboard`):**
   - Click **Load Demo HR Dataset** in the sidebar.
   - Show that 5 synthetic documents are ingested and processed, and verify the sidebar **LLM Runtime Status (llama.cpp)** shows the server online.
2. **Document Management (`2. Document Management`):**
   - Show the metadata table (`HR_Policy_v1.txt` Jan 2025 `v1`, `HR_FAQ.txt` Feb 2025 `faq`, `HR_Policy_Revision_v2.txt` Mar 2025 `v2` superseding `HR Policy v1`, plus the two conflicting Travel policies).
   - Open **Extracted Text** and **Manage Version & Metadata** to show traceability and editability.
3. **Demo Case 1 – Resolved Conflict (`3. Ask TruthGuard`):**
   - Click **Demo 1 (Resolved): Leave Carry-Forward** -> *"How many leave days can I carry forward?"* and submit.
   - Point out all proof points on screen:
     - **Retrieval:** All 3 leave documents retrieved with dates/versions.
     - **Multi-Agent Interaction:** Synthesizer candidate answer vs Critic adversarial audit.
     - **Contradiction & Staleness Detection:** 10 vs 15 vs 12 days flagged; `HR_Policy_v1.txt` detected as superseded.
     - **Evidence-Based Resolution:** Green **RESOLVED** banner citing **12 leave days** from `HR_Policy_Revision_v2.txt`, explaining `v1` is `SUPERSEDED` and `HR_FAQ.txt` (`15 days`) is `CONTRADICTED` (informational FAQ, not official policy).
4. **Demo Case 2 – Unresolved Conflict (`3. Ask TruthGuard`):**
   - Click **Demo 2 (Unresolved): Domestic Travel Meal Cap** -> *"What is the domestic business travel meal allowance?"* and submit.
   - Show the red **UNRESOLVED** banner: `Travel_Expense_Policy_Global.txt` (`$60/day`) and `Travel_Reimbursement_Policy_Corp.txt` (`$45/day`) share equal authority (`authoritative_policy`), same effective date, and no explicit supersession—so TruthGuard refuses to guess and recommends human review.
5. **Evidence Viewer & Conflict Visualization (`4. Evidence Viewer` & `5. Conflict Visualization`):**
   - Show side-by-side accepted vs rejected/conflicting cards and the Plotly Source Disposition Map.
6. **Conflict-Aware Evidence Ledger (`6. Evidence Ledger`):**
   - Show both saved ledger entries, filter by `RESOLVED` / `UNRESOLVED`, inspect claim statuses and reason codes, and click **Download Ledger Record (JSON)**.

---

## 3. Anticipated 10-Minute Jury Q&A (Beginner-Friendly Answers)

- **Q1: Why not just put a better prompt in a single chatbot?**
  - *Answer:* A single prompt blends contradicting numbers or hides uncertainty inside fluent prose. Separating the **Synthesizer** from an adversarial **Critic** and putting final precedence into deterministic Python rules (`ResolutionEngine`) guarantees reproducible, auditable decisions.
- **Q2: Does the newest document always win in TruthGuard?**
  - *Answer:* **No.** An informational FAQ from February or May 2025 cannot override an official HR Policy from January 2025. TruthGuard checks **explicit supersession**, **applicability**, and **source authority** before dates.
- **Q3: Why use both ChromaDB and BM25?**
  - *Answer:* ChromaDB embeddings capture meaning (*"carry forward"* vs *"roll over"*), while BM25 captures exact numbers (`10`, `12`, `$45`) and identifiers (`v1`, `v2`). Combining both avoids missing exact policy clauses.
- **Q4: How do you prevent the LLM from hallucinating citations or falling for prompt injection?**
  - *Answer:* Document text is wrapped in sanitized `<retrieved_evidence>` delimiters treated strictly as data. Both agents strip any document/chunk IDs not in the retrieved set, and the Critic downgrades any `SUPPORTED` claim lacking real evidence to `UNSUPPORTED`.
- **Q5: What happens if the local LLM returns bad JSON or times out?**
  - *Answer:* `LlamaCppClient` enforces Pydantic schemas via `llama-server`'s `response_format` (with automatic `json_object` fallback), retries invalid JSON up to `max_retries`, and catches timeouts/offline errors cleanly without crashing the UI or corrupting SQLite.
