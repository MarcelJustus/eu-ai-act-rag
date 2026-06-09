from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
CHROMA_DIR = BASE_DIR / "chroma_db"
EVALS_DIR = BASE_DIR / "evals"

EMBEDDING_MODEL = "mistral-embed"
GENERATION_MODEL = "mistral-small-latest"

CHROMA_COLLECTION = "eu_ai_act"
RETRIEVAL_TOP_K = 5
