import os
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "data"
DB_DIR = "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("GEMINI-MODEL", "Gemini 3.5 Flash Lite")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4