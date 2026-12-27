from collections import defaultdict
import hmac
import os
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import config
from query_logger import log_query
from rag import answer_with_details

app = FastAPI(title="Kestrel Nova HR Policy RAG Bot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)
SESSIONS: dict[str, list[tuple[str, str]]] = defaultdict(list)


def verify_api_key(x_api_key: str | None = Header(default=None)):
    if not config.API_KEY:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, config.API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


class ChatIn(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=2000)

    @field_validator("session_id", "message")
    @classmethod
    def strip_and_require_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace.")
        return cleaned


@app.post("/chat", dependencies=[Depends(verify_api_key)])
def chat(body: ChatIn):
    hist = SESSIONS[body.session_id]
    try:
        result = answer_with_details(body.message, hist)
    except (RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to generate response.") from exc

    hist.append(("Staff", body.message))
    hist.append(("Assistant", result["reply"]))
    max_msgs = max(2, config.MAX_HISTORY_TURNS * 2)
    if len(hist) > max_msgs:
        SESSIONS[body.session_id] = hist[-max_msgs:]

    log_query(
        channel="api",
        session_id=body.session_id,
        question=body.message,
        rewritten_query=result["rewritten_query"],
        sources=result["sources"],
        chunks=result["chunks"],
        refused=result["refused"],
        latency_ms=result["latency_ms"],
    )

    return {
        "reply": result["reply"],
        "sources": result["sources"],
        "rewritten_query": result["rewritten_query"],
        "refused": result["refused"],
        "latency_ms": result["latency_ms"],
    }


@app.delete("/sessions/{session_id}", dependencies=[Depends(verify_api_key)])
def clear_session(session_id: str):
    existed = SESSIONS.pop(session_id, None) is not None
    return {"session_id": session_id, "cleared": existed}


@app.get("/")
def health():
    db_exists = os.path.isdir(config.DB_DIR) and os.path.isfile(
        os.path.join(config.DB_DIR, "chroma.sqlite3")
    )
    return {
        "status": "running" if db_exists else "degraded",
        "db_ready": db_exists,
        "api_key_required": bool(config.API_KEY),
    }
