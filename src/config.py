import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHROMA_DIR = DATA_DIR / "chroma"
BM25_PATH = DATA_DIR / "bm25_corpus.pkl"
GOLDEN_QA_PATH = DATA_DIR / "golden_qa.json"

for d in (RAW_DIR, PROCESSED_DIR, CHROMA_DIR):
    d.mkdir(parents=True, exist_ok=True)

# local model, no API key needed
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEDUP_THRESHOLD = 0.95  # cosine similarity above this = treat as duplicate

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 100))

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = "openai/gpt-oss-120b"  # llama-3.3-70b-versatile was decommissioned by Groq Aug 2026

# below this, don't guess - just say what was checked
MIN_CONFIDENCE_TO_ANSWER = 0.3
