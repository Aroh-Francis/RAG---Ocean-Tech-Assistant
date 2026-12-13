import os
from pathlib import Path

import dotenv


dotenv.load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GENERATION_MODEL = "openai/gpt-oss-20b"
COLLECTION_NAME = "ocean_technology_data"
TEMPERATURE = 0.5
CHUNK_SIZE = 110
CHUNK_OVERLAP = 10
TOP_K = 3
