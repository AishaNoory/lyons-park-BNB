"""
config.py — Central configuration for the Lyons Park BNB Agent.
All environment variables and constants live here.
"""

import os
import logging
from dotenv import load_dotenv

load_dotenv()

# ── Logging ────────────────────────────────────────────────────────────────────
LOG_LEVEL = logging.INFO
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# ── OpenAI ─────────────────────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
# gpt-4.1-nano is cheap, fast, and capable enough for RAG-style QA
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4.1-nano")
OPENAI_TEMPERATURE: float = 0.1
OPENAI_REQUEST_TIMEOUT: int = 45

# ── ChromaDB ───────────────────────────────────────────────────────────────────
CHROMA_HOST: str = os.getenv("CHROMA_HOST", "chromadb")
CHROMA_PORT: str = os.getenv("CHROMA_PORT", "8000")
CHROMA_COLLECTION_NAME: str = "Lyons_collection"

# ── Text Embedding Inference (TEI) ─────────────────────────────────────────────
# Points to the dedicated Hugging-Face TEI container
TEI_HOST: str = os.getenv("TEI_HOST", "tei")
TEI_PORT: str = os.getenv("TEI_PORT", "8080")
TEI_BASE_URL: str = f"http://{TEI_HOST}:{TEI_PORT}"

# ── PostgreSQL ─────────────────────────────────────────────────────────────────
DATABASE_URL: str = os.getenv(
    "DATABASE_URL", "postgresql://user:password@postgres:5433/chatdb"
)
POSTGRES_USER: str = os.getenv("POSTGRES_USER", "user")
POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "password")
POSTGRES_HOST: str = os.getenv("POSTGRES_HOST", "postgres")
POSTGRES_PORT: str = os.getenv("POSTGRES_PORT", "5433")
POSTGRES_DB: str = os.getenv("POSTGRES_DB", "chatdb")

# ── Indexing / chunking ─────────────────────────────────────────────────────────
CHUNK_SIZE: int = 384
CHUNK_OVERLAP: int = 20
BATCH_SIZE: int = 5
MAX_DOCUMENTS_PER_BATCH: int = 2
DATA_DIR: str = os.getenv("DATA_DIR", "/app/Data")
MAX_FILE_SIZE_BYTES: int = 50 * 1024 * 1024   # 50 MB hard cap per file
MAX_CONTENT_CHARS: int = 100_000              # 100 KB of text per doc
INDEXING_LOCK_FILE: str = os.getenv("INDEXING_LOCK_FILE", "/tmp/indexing.lock")

# ── Agent / retrieval ───────────────────────────────────────────────────────────
SIMILARITY_TOP_K: int = 6
MEMORY_TOKEN_LIMIT: int = 4_000
CONVERSATION_CONTEXT_WINDOW: int = 6          # last N messages sent to agent
CONVERSATION_MAX_STORED: int = 20             # max stored per session

# ── File support ────────────────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS: set = {".txt", ".md", ".csv", ".json", ".pdf", ".docx", ".xlsx", ".xls"}

# ── Logfire (optional) ─────────────────────────────────────────────────────────
LOGFIRE_TOKEN: str = os.getenv("LOGFIRE_TOKEN", "")