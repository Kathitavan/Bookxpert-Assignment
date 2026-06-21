"""Application configuration and constants."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = PROJECT_ROOT / "db"

# FAISS specific paths
FAISS_INDEX_PATH = DB_PATH / "faiss.index"
METADATA_PATH = DB_PATH / "metadata.json"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GENERATION_MODEL = "llama-3.1-8b-instant"  # Using Groq model
SUPPORTED_EXTENSIONS = (".pdf", ".docx")

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH.mkdir(parents=True, exist_ok=True)
