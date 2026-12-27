# Kestrel Nova Ltd — HR Policy RAG Assistant

A Retrieval-Augmented Generation (RAG) chatbot built with **LangChain**, **ChromaDB**, **HuggingFace Sentence Transformers**, **Google Gemini**, **FastAPI**, and **Streamlit**. It answers employee questions strictly from indexed Kestrel Nova Ltd policy documents and cites the supporting source files and policy sections.

## Features

- **Grounded answers with citations:** Prompt rules restrict responses to retrieved policy excerpts (`<context>`) and enforce a consistent refusal message when information is missing.
- **Prompt-injection protection:** Retrieved context and user questions are isolated inside `<context>` / `<question>` tags and treated as untrusted data.
- **Follow-up query rewriting:** Multi-turn follow-up questions are rewritten into standalone search queries before vector retrieval.
- **Relevance-threshold abstention:** Low-scoring queries are rejected before calling Gemini (`RELEVANCE_THRESHOLD`), saving tokens and reducing hallucinations.
- **Streaming Streamlit UI:** Token-by-token streaming, starter suggestion pills, compact retrieved-context viewer with similarity scores, and a sidebar **Clear chat** button.
- **Hardened FastAPI backend:** Request validation, capped per-session history, CORS allowlist, optional `X-API-Key` auth, `DELETE /sessions/{session_id}`, and `db_ready` health reporting.
- **Observability & evaluation:** Structured JSONL query logging (`logs/queries.jsonl`), a 13-test offline `unittest` suite, and a 20-case evaluation script (`eval.py`).

## Architecture

### High-Level System Architecture

```mermaid
flowchart TB
    User["Employee / Client"]

    subgraph Interfaces["Interfaces"]
        UI["Streamlit UI (app.py)<br/>Streaming + Context Viewer"]
        API["FastAPI Backend (api.py)<br/>Validation + CORS + API Key"]
    end

    subgraph Core["RAG Core & Config"]
        Config["config.py<br/>.env + Thresholds"]
        RAG["rag.py<br/>Lazy Init + Rewrite + Retrieve + Stream"]
        Logger["query_logger.py<br/>JSONL Append"]
    end

    subgraph Ingestion["Offline Ingestion"]
        Data["data/ (.txt, .pdf)"]
        Ingest["ingest.py<br/>Load + Normalize + Split"]
    end

    subgraph Storage["Vector Store & Logs"]
        DB[("ChromaDB (chroma_db/)")]
        Logs[("logs/queries.jsonl")]
    end

    subgraph Models["Models"]
        Emb["HuggingFace Embeddings<br/>all-MiniLM-L6-v2"]
        LLM["Google Gemini<br/>ChatGoogleGenerativeAI"]
    end

    subgraph Quality["Testing & Evaluation"]
        Tests["tests/test_bot.py<br/>13 Offline Unittests"]
        Eval["eval.py + eval_dataset.json<br/>20 Eval Cases"]
    end

    User --> UI
    User --> API
    UI -->|"prepare_answer / stream_reply"| RAG
    API -->|"answer_with_details"| RAG
    UI --> Logger
    API --> Logger
    Logger --> Logs

    Data --> Ingest
    Ingest --> Emb
    Ingest --> DB

    Config -.-> Ingest
    Config -.-> RAG
    Config -.-> API
    Config -.-> Logger

    RAG --> Emb
    RAG --> DB
    RAG --> LLM

    Eval --> RAG
    Tests -.->|"mocks DB & LLM"| RAG
    Tests -.-> API
    Tests -.-> Ingest
```

### Offline Document Ingestion Pipeline

```mermaid
flowchart LR
    Docs["data/*.txt & data/*.pdf"] --> Load["Loaders (PyPDFLoader / TextLoader)"]
    Load --> Meta["Normalize Metadata<br/>source filename + PDF page_number"]
    Meta --> Split["RecursiveCharacterTextSplitter<br/>chunk_size=800, overlap=100"]
    Split --> Guard{"chunks > 0?"}
    Guard -->|"No"| Abort["Abort (keep existing chroma_db/)"]
    Guard -->|"Yes"| Clean["Remove old chroma_db/<br/>(catch Windows file lock)"]
    Clean --> Embed["all-MiniLM-L6-v2 Embeddings"]
    Embed --> Save[("Persist to chroma_db/")]
```

### Runtime Query & Streaming Flow

```mermaid
sequenceDiagram
    actor User as Employee / Client
    participant Entry as app.py / api.py
    participant RAG as rag.py
    participant DB as ChromaDB
    participant LLM as Google Gemini
    participant Log as query_logger.py

    User->>Entry: Ask question (+ session history)
    Entry->>RAG: prepare_answer() or answer_with_details()

    alt Follow-up question with prior user turn
        RAG->>LLM: rewrite_query(history, question)
        LLM-->>RAG: Standalone search query
    else First question
        RAG->>RAG: Use original question
    end

    RAG->>DB: similarity_search_with_relevance_scores(query, k=TOP_K)
    DB-->>RAG: Candidate chunks + scores
    RAG->>RAG: Filter score >= RELEVANCE_THRESHOLD

    alt No chunk passes threshold
        RAG-->>Entry: FALLBACK_ANSWER (refused=true, LLM skipped)
    else One or more chunks pass
        RAG->>LLM: invoke() [API] or stream() [UI] with XML-fenced context
        LLM-->>Entry: Grounded answer + policy section citations
    end

    Entry->>Log: log_query() -> logs/queries.jsonl
    Entry-->>User: Reply + clean sources (+ chunks in UI)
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
├── eval_dataset.json      # 20 Kestrel Nova HR evaluation cases
├── data/                  # Indexed policy documents (.txt / .pdf)
│   ├── 01_annual_leave_policy.txt
│   └── 02_sick_leave_policy.txt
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
| `RELEVANCE_THRESHOLD` | `0.25` | Minimum relevance score required to call the LLM |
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
