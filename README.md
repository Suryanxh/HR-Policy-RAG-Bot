# Kestrel Nova Ltd — HR Policy RAG Assistant

A Retrieval-Augmented Generation (RAG) chatbot built with **LangChain**, **ChromaDB**, **HuggingFace Sentence Transformers**, **Google Gemini**, **FastAPI**, and **Streamlit**. It answers employee questions strictly from indexed Kestrel Nova Ltd policy documents and cites the supporting source files and policy sections.

## Features

- **Grounded answers with citations:** Prompt rules restrict responses to retrieved policy excerpts (`<context>`) and enforce a consistent refusal message when information is missing.
- **Prompt-injection protection:** Retrieved context and user questions are isolated inside `<context>` / `<question>` tags and treated as untrusted data.
- **Follow-up query rewriting:** Multi-turn follow-up questions are rewritten into standalone search queries before vector retrieval.
- **Relevance-threshold abstention:** Low-scoring queries are rejected before Gemini generates an answer (`RELEVANCE_THRESHOLD`), saving tokens and reducing hallucinations.
- **Streaming Streamlit UI:** Token-by-token streaming, starter suggestion pills, compact retrieved-context viewer with similarity scores, and a sidebar **Clear chat** button.
- **Hardened FastAPI backend:** Request validation, capped per-session history, CORS allowlist, optional `X-API-Key` auth, `DELETE /sessions/{session_id}`, and `db_ready` health reporting.
- **Observability & evaluation:** Structured JSONL query logging (`logs/queries.jsonl`), a 13-test offline `unittest` suite, and a 25-case evaluation script (`eval.py`).

## Architecture

### High-Level System Architecture

```mermaid
flowchart TB
    User(["Employee / Client"])

    subgraph APP["Interfaces"]
        direction LR
        UI["Streamlit UI<br/>app.py"]
        API["FastAPI<br/>api.py"]
    end

    RAG["RAG core<br/>rag.py"]
    LOG["query_logger.py"]

    DB[("ChromaDB<br/>chroma_db/")]
    LOGS[("logs/queries.jsonl")]
    EMB["all-MiniLM-L6-v2<br/>local embeddings"]
    LLM{{"Google Gemini"}}
    ING["ingest.py<br/>offline"]
    DATA[/"data/<br/>.txt and .pdf"/]

    User --> UI
    User --> API
    UI -->|"prepare_answer / stream_reply"| RAG
    API -->|"answer_with_details"| RAG
    UI --> LOG
    API --> LOG
    LOG --> LOGS

    RAG -->|"embed query"| EMB
    RAG <-->|"search"| DB
    RAG <-->|"rewrite and answer"| LLM

    DATA --> ING
    ING -->|"embed chunks"| EMB
    ING -->|"persist"| DB

    classDef core fill:#a7f3d0,stroke:#047857,color:#111
    classDef store fill:#fde68a,stroke:#b45309,color:#111
    classDef ext fill:#ddd6fe,stroke:#6d28d9,color:#111
    class RAG core
    class DB,LOGS store
    class LLM ext
```

Settings for these components come from `config.py` (loaded from `.env`).

### Offline Document Ingestion Pipeline

```mermaid
flowchart TD
    A[/"data/*.txt and data/*.pdf"/] --> B["Load<br/>TextLoader / PyPDFLoader"]
    B --> C["Normalize metadata<br/>filename and PDF page_number"]
    C --> D["Split<br/>chunk_size=800, overlap=100"]
    D --> E{"Any chunks?"}
    E -->|No| F(["Abort and keep existing chroma_db/"])
    E -->|Yes| G{"Can old chroma_db/<br/>be removed?"}
    G -->|"No (file lock)"| H(["Stop with a clear error"])
    G -->|Yes| I["Embed with all-MiniLM-L6-v2"]
    I --> J[("Persist to chroma_db/")]

    classDef stop fill:#fecaca,stroke:#b91c1c,color:#111
    classDef store fill:#fde68a,stroke:#b45309,color:#111
    class F,H stop
    class J store
```

### Runtime Query & Streaming Flow

```mermaid
sequenceDiagram
    autonumber
    actor U as Employee / Client
    participant E as app.py / api.py
    participant R as rag.py
    participant D as ChromaDB
    participant G as Gemini
    participant L as query_logger.py

    U->>E: Question
    E->>R: prepare_answer() or answer_with_details()

    opt Follow-up with a prior user turn
        R->>G: rewrite_query(history, question)
        G-->>R: Standalone search query
    end

    R->>D: Similarity search (k=TOP_K)
    D-->>R: Chunks and scores
    R->>R: Keep scores >= RELEVANCE_THRESHOLD

    alt No chunk passes
        R-->>E: FALLBACK_ANSWER (refused=true)
    else At least one chunk passes
        R->>G: invoke() for API, stream() for UI
        G-->>R: Grounded answer
        R-->>E: Answer and sources
    end

    E->>L: log_query()
    E-->>U: Reply and sources (UI also shows chunks)
```

### Testing & Evaluation Coverage

```mermaid
flowchart LR
    T["tests/test_bot.py<br/>13 offline tests, mocked DB and LLM"]
    V["eval.py<br/>25 cases from eval_dataset.json"]
    T --> RAG["rag.py"]
    T --> API["api.py"]
    T --> ING["ingest.py"]
    V --> RAG
```

## Project Structure

```text
.
├── api.py                 # FastAPI REST API
├── app.py                 # Streamlit chat UI (streaming)
├── config.py              # Environment-driven configuration & validation
├── ingest.py              # Document ingestion into ChromaDB
├── rag.py                 # Lazy-loaded RAG pipeline, rewriting & streaming helpers
├── query_logger.py        # Structured JSONL query logger
├── eval.py                # Offline retrieval & end-to-end evaluation runner
├── eval_dataset.json      # 25 Kestrel Nova policy evaluation cases
├── data/                  # Indexed policy documents (.txt / .pdf)
│   ├── 01_annual_leave_policy.txt
│   ├── 02_sick_leave_policy.txt
│   ├── 03_remote_hybrid_work_policy.txt
│   └── 04_business_travel_policy.txt
├── docs/                  # Non-indexed reference files & progress tracker
├── tests/
│   └── test_bot.py        # Offline unittest suite (13 tests)
├── .env.example           # Environment variable template
└── requirements.txt       # Pinned Python dependencies
```

## Setup

1. **Create and activate a virtual environment** (Python 3.10–3.12 recommended):
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```
   *(macOS/Linux: `source venv/bin/activate`)*

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```powershell
   copy .env.example .env
   ```
   Set `GOOGLE_API_KEY` in `.env` (get one from Google AI Studio).

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | *(required)* | Google Gemini API key |
| `GEMINI_MODEL` | `models/gemini-3.5-flash-lite` | Gemini model name |
| `RELEVANCE_THRESHOLD` | `0.25` | Minimum relevance score required to generate an answer |
| `MAX_HISTORY_TURNS` | `6` | Maximum conversation turns retained per session |
| `ALLOWED_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Comma-separated CORS origins for `api.py` |
| `API_KEY` | *(empty)* | Optional `X-API-Key` header required by `api.py` when set |
| `LOG_PATH` | `logs/queries.jsonl` | Path for structured query logs |

## Usage

### 1. Build (or rebuild) the vector database
Stop any running Streamlit or FastAPI process first (Windows locks ChromaDB files), then run:
```powershell
python ingest.py
```

### 2. Run the Streamlit chat UI
```powershell
streamlit run app.py
```
Opens at `http://localhost:8501`.

### 3. Run the FastAPI backend
```powershell
uvicorn api:app --reload --port 8000
```
Interactive API docs are available at `http://localhost:8000/docs`.

Endpoints:
- `GET /` — health check (`status`, `db_ready`, `api_key_required`)
- `POST /chat` — body: `{"session_id": "user-1", "message": "How many sick days do I get?"}`
- `DELETE /sessions/{session_id}` — clears conversation history for a session

If `API_KEY` is set in `.env`, pass `-H "X-API-Key: <your-key>"` on `POST /chat` and `DELETE /sessions/{id}`.

## Testing & Evaluation

Run the offline unit test suite (no API key or network needed):
```powershell
python -m unittest discover -s tests -v
```

Run offline retrieval & threshold evaluation:
```powershell
python eval.py --retrieval-only
```

Run full end-to-end evaluation against Gemini and save a JSON report:
```powershell
python eval.py --output eval_report.json
```

## Notes & Known Limitations

- **Single-process session state:** `api.py` stores chat history in memory (`SESSIONS`), capped to `MAX_HISTORY_TURNS` turns. For multi-worker deployments, back sessions with Redis or SQLite.
- **Re-ingestion lock on Windows:** `ingest.py` refuses to proceed if `data/` yields 0 chunks and reports a clear error if ChromaDB files are held open by a running server.
- **`langchain-community` deprecation warning:** `PyPDFLoader` and `TextLoader` currently come from `langchain-community` (0.4.2), which emits a sunset warning on import.
- **Direct UI mode:** `app.py` calls `rag.py` directly for simplicity and native streaming; `api.py` exposes the same core pipeline over HTTP for external clients.