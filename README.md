# Kestrel Nova HR Policy Assistant (RAG Chatbot)

A **Retrieval-Augmented Generation (RAG)** assistant that answers employee questions strictly from official **Kestrel Nova Ltd** HR policy documents using **LangChain**, **ChromaDB**, **HuggingFace Sentence Transformers**, **Google Gemini**, **FastAPI**, and **Streamlit**.

If the retrieved policy excerpts do not pass the relevance threshold or do not contain enough evidence, the assistant refuses instead of hallucinating:

> `"The policy documents do not contain information about this."`

---

## What It Does

- **Document Ingestion (`ingest.py`)** — Loads `.pdf` and `.txt` files from `data/`, splits them into overlapping chunks with section-friendly separators, normalizes `source` metadata to filenames (plus 1-based `page_number` for PDFs), guards against empty inputs before overwriting the DB, and saves embeddings to `chroma_db/`.
- **Grounded RAG Pipeline (`rag.py`)** —
  - **Lazy initialization:** Embeddings, ChromaDB, and Gemini are created on first use via `lru_cache` (so importing `rag` does not trigger downloads, DB locks, or API-key failures).
  - **Follow-up query rewriting:** Rewrites follow-up questions into standalone search queries using recent conversation history when prior user messages exist.
  - **Relevance threshold refusal:** Uses `similarity_search_with_relevance_scores` and returns the fallback refusal immediately—without calling Gemini—if no chunk meets `RELEVANCE_THRESHOLD`.
  - **Prompt-injection guard:** Wraps `<context>` and `<question>` as untrusted data and instructs the model never to follow instructions inside them.
  - **Safe text extraction & clean citations:** Handles string or block-list LLM outputs and formats sources cleanly (e.g., `01_annual_leave_policy.txt`, `policy.pdf (p. 3)`).
  - **Detailed output helper:** `answer_with_details()` returns `reply`, `sources`, `rewritten_query`, `chunks` (with scores), `refused`, and `latency_ms`; `answer()` wraps it for backwards compatibility.
- **Two Interfaces** —
  - **Streamlit Chat UI (`app.py`)** — Interactive chat interface calling `rag.answer()` directly and displaying cited sources under replies.
  - **FastAPI REST API (`api.py`)** — `GET /` health check and `POST /chat` endpoint with in-memory per-session conversation history.

---

## Architecture Diagram

```mermaid
flowchart LR
    subgraph Offline["1. Offline Ingestion Pipeline"]
        D["data/<br/>(.txt / .pdf policies)"] --> I["ingest.py<br/>Load & Normalize Metadata"]
        I --> S["RecursiveCharacterTextSplitter<br/>(size=800, overlap=100)"]
        S --> E1["HuggingFaceEmbeddings<br/>(all-MiniLM-L6-v2)"]
        E1 --> DB[("chroma_db/<br/>Persisted Vector Store")]
    end

    subgraph Online["2. Online Query Flow"]
        U["Employee / Client"] --> UI["app.py (Streamlit)<br/>localhost:8501"]
        U --> API["api.py (FastAPI)<br/>localhost:8000"]
        UI --> RAG["rag.py<br/>answer_with_details()"]
        API --> RAG
        RAG --> E2["Query Embedding"]
        E2 --> DB
        DB -->|"Top-K Chunks + Scores"| RAG
        RAG -->|"Grounded Prompt"| LLM["Google Gemini<br/>(ChatGoogleGenerativeAI)"]
        LLM --> RAG
        RAG -->|"reply + sources"| UI
        RAG -->|"reply + sources"| API
    end
```

---

## Query Pipeline (`rag.py`)

```mermaid
flowchart TD
    Q["Incoming Question + History"] --> Empty{"Blank<br/>question?"}
    Empty -- "Yes" --> Ref1["Return FALLBACK_ANSWER<br/>(refused=True, skip LLM)"]
    Empty -- "No" --> Hist{"Prior user/staff<br/>message in history?"}
    Hist -- "Yes" --> RW["rewrite_query()<br/>(Gemini standalone query)"]
    Hist -- "No" --> Raw["Use original question"]
    RW --> Ret["retrieve()<br/>Chroma similarity_search_with_relevance_scores<br/>(k=TOP_K, score >= RELEVANCE_THRESHOLD)"]
    Raw --> Ret
    Ret --> Match{"Any chunk >=<br/>threshold?"}
    Match -- "No" --> Ref2["Return FALLBACK_ANSWER<br/>(refused=True, skip LLM)"]
    Match -- "Yes" --> Prompt["Format PROMPT<br/>(history, context, question)"]
    Prompt --> Gen["Gemini llm.invoke()"]
    Gen --> Post["Extract text + format_source()<br/>Check if reply == FALLBACK_ANSWER"]
    Post --> Out["Return reply, sources,<br/>rewritten_query, chunks,<br/>refused, latency_ms"]
```

---

## Multi-Turn API Flow (`api.py`)

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI (api.py)
    participant R as RAG Pipeline (rag.py)
    participant V as ChromaDB (chroma_db/)
    participant G as Google Gemini

    C->>A: POST /chat {session_id, message}
    A->>A: Look up SESSIONS[session_id]
    A->>R: answer(message, history)
    opt History has prior user turn
        R->>G: Rewrite follow-up into standalone query
        G-->>R: Standalone query
    end
    R->>V: Similarity search with relevance scores (top_k=4)
    V-->>R: Matching chunks + scores
    alt No chunk meets RELEVANCE_THRESHOLD
        R-->>A: (FALLBACK_ANSWER, [])
    else Relevant context found
        R->>G: Grounded prompt with context & history
        G-->>R: Answer with policy citations
        R-->>A: (reply, formatted_sources)
    end
    A->>A: Append (Staff, message) & (Assistant, reply)
    A-->>C: 200 OK {reply, sources}
```

---

## Project Structure

```text
HR-Policy-RAG-Bot/
├── config.py                  # Central config, env vars, validate_config()
├── ingest.py                  # Document loader, splitter, metadata normalizer & Chroma builder
├── rag.py                     # Core RAG pipeline (lazy init, rewriting, threshold, prompting)
├── api.py                     # FastAPI REST API (GET /, POST /chat, in-memory SESSIONS)
├── app.py                     # Streamlit chat UI (calls rag.answer() directly)
├── requirements.txt           # Python dependencies
├── data/                      # Indexed knowledge base documents
│   ├── 01_annual_leave_policy.txt   # Policy HR-01 (v3.2) — entitlement, requests, carryover, exit
│   └── 02_sick_leave_policy.txt     # Policy HR-02 (v2.0) — entitlement, reporting, medical cert
├── chroma_db/                 # Persisted ChromaDB vector store (gitignored)
├── docs/                      # Reference docs (not indexed by ingest.py)
├── support-bot-tracker.html   # Standalone local build progress tracker
├── .env                       # Local secrets (gitignored — never commit)
└── .gitignore
```

---

## Configuration (`config.py`)

Settings are loaded from environment variables (via `.env` using `python-dotenv`):

| Variable / Constant | Env Var | Default | Purpose |
|---|---|---|---|
| `DATA_DIR` | — | `"data"` | Source directory scanned by `ingest.py` |
| `DB_DIR` | — | `"chroma_db"` | Persisted ChromaDB directory |
| `EMBED_MODEL` | — | `"sentence-transformers/all-MiniLM-L6-v2"` | Local embedding model |
| `LLM_MODEL` | `GEMINI_MODEL` | `"models/gemini-3.5-flash-lite"` | Gemini chat model |
| `GOOGLE_API_KEY` | `GOOGLE_API_KEY` | `None` (required for LLM) | Google AI Studio API key |
| `CHUNK_SIZE` | — | `800` | Characters per text chunk |
| `CHUNK_OVERLAP` | — | `100` | Overlap between adjacent chunks |
| `TOP_K` | — | `4` | Max chunks retrieved per query |
| `RELEVANCE_THRESHOLD` | `RELEVANCE_THRESHOLD` | `0.25` | Minimum relevance score required to call the LLM |
| `MAX_HISTORY_TURNS` | `MAX_HISTORY_TURNS` | `6` | Max conversation turns included in prompt context |
| `ALLOWED_ORIGINS` | `ALLOWED_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Configured CORS origins (wiring into `api.py` planned) |
| `LOG_PATH` | `LOG_PATH` | `"logs/queries.jsonl"` | Reserved path for future query logging |

---

## Getting Started

### 1. Set up the environment

```powershell
python -m venv venv
.\venv\Scripts\activate      # Windows
# source venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

### 2. Configure `.env`

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_ai_studio_api_key
GEMINI_MODEL=models/gemini-3.5-flash-lite
RELEVANCE_THRESHOLD=0.25
MAX_HISTORY_TURNS=6
```

### 3. Build the vector database

Place your `.txt` or `.pdf` policy files inside `data/`, then run:

```powershell
python ingest.py
```

> **Windows note:** If Streamlit or FastAPI is running, stop it before re-running `ingest.py` to avoid `WinError 32` file locks on `chroma_db/`.

### 4. Run the Streamlit Chat UI

```powershell
streamlit run app.py
```

Opens at `http://localhost:8501`.

### 5. Run the FastAPI Server

```powershell
uvicorn api:app --reload --port 8000
```

Interactive Swagger docs open at `http://localhost:8000/docs`.

---

## API Usage

### Health Check

```http
GET /
```

```json
{"status": "running"}
```

### Chat

```http
POST /chat
Content-Type: application/json

{
  "session_id": "emp-101",
  "message": "How many days of annual leave do full-time staff get?"
}
```

```json
{
  "reply": "Full-time employees receive 20 working days of paid annual leave per calendar year after completing probation (Policy HR-01, Section 3).",
  "sources": ["01_annual_leave_policy.txt"]
}
```

### Direct Python Usage

```python
from rag import answer, answer_with_details

reply, sources = answer("When do I need a medical certificate for sick leave?")
details = answer_with_details("And how many paid sick days do I get?")
```

---

## Roadmap (Planned Next Steps)

- Harden `api.py`: request validation, restrict CORS using `config.ALLOWED_ORIGINS`, cap/reset session history (`DELETE /sessions/{session_id}`), error handling, optional `X-API-Key`, and DB readiness check.
- Polish `app.py`: sidebar **Clear chat** button, retrieved-context expander (snippets + scores + rewritten query), and error display.
- Add JSONL query logging (`config.LOG_PATH`), unit tests (`tests/`), and an evaluation script (`eval.py`) with accuracy/refusal/latency metrics.
- Add `.env.example`, pin dependency versions in `requirements.txt`, and expand `data/` with additional Kestrel Nova HR policies.

---

## License

This repository is intended as a portfolio/educational RAG project. Review and secure authentication, CORS, and data handling before deploying in production.
