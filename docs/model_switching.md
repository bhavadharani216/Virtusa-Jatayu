# TruthGuard Model Switching Guide (`llama.cpp` Local vs Remote/Lab Host)

TruthGuard keeps **`openai/gpt-oss-20b`** (`DEFAULT_PRIMARY_MODEL`) as the primary configured target across code and default config ([`src/llm/model_config.py`](../src/llm/model_config.py)), while allowing clean, honest switching to **`qwen2.5-1.5b-instruct-q4_k_m`** (`local_test` profile) on constrained laptops (`13.85 GiB` usable RAM) over the same OpenAI-compatible `llama.cpp` HTTP API.

> **Important:** Never alias Qwen 2.5 1.5B as `openai/gpt-oss-20b`. TruthGuard displays both the primary target and the active loaded model honestly in `scripts/check_llm.py` and the Streamlit sidebar.

---

## Available Configuration Profiles

| Profile (`TRUTHGUARD_LLM_PROFILE`) | Template File | `TRUTHGUARD_LLM_MODEL` | Hardware Requirement |
|---|---|---|---|
| `primary` *(default)* | [`.env.gpt-oss-20b.example`](../.env.gpt-oss-20b.example) | `openai/gpt-oss-20b` | `>= 24–32 GB` system RAM or `>= 16 GB` VRAM GPU |
| `local_test` | [`.env.local-qwen.example`](../.env.local-qwen.example) | `qwen2.5-1.5b-instruct-q4_k_m` | Fits comfortably in `<= 16 GB` laptop RAM (`~1.04 GiB` GGUF) |

All runtime agents (`SynthesizerAgent`, `CriticAgent`) and UI helpers read `get_llm_config()` from [`src/llm/model_config.py`](../src/llm/model_config.py). No Python code changes are needed to switch models or endpoints.

---

## Mode A: Temporary Local Laptop Testing (Qwen 2.5 1.5B)

1. **Select the local testing profile in `.env`:**
   ```powershell
   copy .env.local-qwen.example .env
   ```
   *(Or set `$env:TRUTHGUARD_LLM_PROFILE = "local_test"` in your PowerShell session without modifying `.env`.)*

2. **Start `llama-server.exe` with the local Qwen GGUF (no misleading alias):**
   ```powershell
   & "E:\PROJECTS\Tools\llama.cpp\llama-server.exe" `
     -m "E:\PROJECTS\Models\Local-Test\qwen2.5-1.5b-instruct-q4_k_m.gguf" `
     --host 127.0.0.1 --port 8080 --ctx-size 4096 --threads 8 -ngl 0 --jinja
   ```

3. **Verify & launch TruthGuard (second PowerShell terminal):**
   ```powershell
   .venv\Scripts\python.exe scripts\check_llm.py
   .venv\Scripts\streamlit.exe run app.py
   ```
   **Expected `check_llm.py` output:** `Primary target model: openai/gpt-oss-20b`, `Active profile: local_test`, `Configured active model: qwen2.5-1.5b-instruct-q4_k_m`, `[INFO] ... temporary local testing mode active`.

---

## Mode B: Switching to GPT-OSS 20B on a Compatible Remote or Lab Machine

### Step 1: On the >=24–32 GB RAM (or >=16 GB VRAM) Host
1. Place `gpt-oss-20b-MXFP4.gguf` (`~11.28 GiB`) outside source code (for example `E:\PROJECTS\Models\GPT-OSS-20B\gpt-oss-20b-MXFP4.gguf` or `/models/gpt-oss-20b-MXFP4.gguf`).
2. Start `llama-server` with the model identifier matching `DEFAULT_PRIMARY_MODEL`:
   - **If accessing via SSH tunnel (recommended):**
     ```bash
     ./llama-server -m /models/gpt-oss-20b-MXFP4.gguf --alias "openai/gpt-oss-20b" --host 127.0.0.1 --port 8080 --ctx-size 4096 --jinja
     ```
     Then on your laptop, open an SSH tunnel forwarding local `8080` to the lab host:
     ```powershell
     ssh -N -L 8080:127.0.0.1:8080 user@lab-machine
     ```
   - **If accessing directly over a trusted lab LAN:**
     ```bash
     ./llama-server -m /models/gpt-oss-20b-MXFP4.gguf --alias "openai/gpt-oss-20b" --host 0.0.0.0 --port 8080 --ctx-size 4096 --jinja
     ```

### Step 2: Switch TruthGuard on Your Laptop
1. Activate the primary profile:
   ```powershell
   copy .env.gpt-oss-20b.example .env
   ```
   - Keep `LLAMA_SERVER_URL=http://127.0.0.1:8080` if using the SSH tunnel.
   - Or set `LLAMA_SERVER_URL=http://<lab-machine-ip>:8080` in `.env` if connecting over LAN.
   - Ensure `TRUTHGUARD_LLM_PROFILE=primary` and `TRUTHGUARD_LLM_MODEL=openai/gpt-oss-20b`.
2. **Restart Streamlit** (because `ui/state.py` caches `TruthGuardService` via `@st.cache_resource`):
   ```powershell
   .venv\Scripts\python.exe scripts\check_llm.py
   .venv\Scripts\python.exe scripts\run_evaluation.py --repeats 1
   .venv\Scripts\streamlit.exe run app.py
   ```
   **Note:** SQLite (`data/truthguard.db`) and ChromaDB (`data/chroma_db/`) stay intact across switches—no data loss occurs.
