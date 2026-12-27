from datetime import datetime, timezone
import json
import os
import config


def log_query(
    *,
    channel: str,
    question: str,
    rewritten_query: str,
    sources: list[str],
    chunks: list[dict] | None,
    refused: bool,
    latency_ms: float,
    session_id: str = "default",
    log_path: str | None = None,
) -> None:
    """Append a structured JSONL record for observability; never raise on I/O errors."""
    target = log_path or config.LOG_PATH
    try:
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "channel": channel,
            "session_id": session_id,
            "question": question,
            "rewritten_query": rewritten_query,
            "sources": sources,
            "top_score": chunks[0]["score"] if chunks else None,
            "num_chunks": len(chunks) if chunks else 0,
            "refused": refused,
            "latency_ms": round(float(latency_ms), 1),
        }
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        return
