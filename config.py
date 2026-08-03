"""
Configuration settings for the Codebase Q&A application.
"""

import os
from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "metadata.db"
CHROMA_DIR = DATA_DIR / "chroma_store"

# --- Claude API ---
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = "claude-sonnet-5"
MAX_TOKENS = 4096

# --- Chunking ---
SUPPORTED_EXTENSIONS = {".py"}
MAX_CHUNK_LINES = 200
MIN_CHUNK_LINES = 3

# --- Embedding / ChromaDB ---
CHROMA_COLLECTION_NAME = "codebase_chunks"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # sentence-transformers model used by ChromaDB default

# --- Retrieval ---
TOP_K_RESULTS = 10

# --- Ensure data directory exists ---
DATA_DIR.mkdir(parents=True, exist_ok=True)
