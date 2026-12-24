"""Application settings, read from environment variables or a .env file."""

import os

from dotenv import load_dotenv

load_dotenv()

# Models
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # runs locally

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Retrieval (maximal marginal relevance)
TOP_K = int(os.getenv("TOP_K", "8"))  # chunks sent to the LLM
FETCH_K = int(os.getenv("FETCH_K", "30"))  # candidates considered
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", "0.65"))  # 1 = relevance, 0 = diversity

# Storage
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "documents"
