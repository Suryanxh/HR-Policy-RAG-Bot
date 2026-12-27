import os
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "data"
DB_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-3.5-flash-lite")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.25"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",") if o.strip()
]
API_KEY = os.getenv("API_KEY", "").strip()
LOG_PATH = os.getenv("LOG_PATH", "logs/queries.jsonl")

def validate_config(require_api_key: bool = True) -> None:
    if require_api_key and not GOOGLE_API_KEY:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to your .env file before starting the assistant."
        )