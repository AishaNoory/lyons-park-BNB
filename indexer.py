"""
indexer.py — Standalone document indexing script.

Run this as a one-off job (cron / Docker service with restart: "no") before
or independently of the FastAPI application.  It NEVER runs inside the API
process, preventing duplicate heavy initialization across Uvicorn workers.

Usage:
    python indexer.py

Environment variables are read from config.py / .env.
"""

from __future__ import annotations

import asyncio
import gc
import hashlib  # FIX 1: was used in compute_file_hash() but never imported
import logging
import os
from typing import List, Optional

import chromadb
from llama_index.core import Document, Settings as LlamaSettings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import TokenTextSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from tqdm import tqdm
from sqlalchemy.orm import Session
from sqlalchemy import and_
from db import SessionLocal, IndexState, create_tables
import filelock
from datetime import datetime, timezone

from config import (
    BATCH_SIZE,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHROMA_COLLECTION_NAME,
    CHROMA_HOST,
    CHROMA_PORT,
    DATA_DIR,
    INDEXING_LOCK_FILE,
    MAX_CONTENT_CHARS,
    MAX_DOCUMENTS_PER_BATCH,
    MAX_FILE_SIZE_BYTES,
    SUPPORTED_EXTENSIONS,
)
from embeddings import get_embed_model

logger = logging.getLogger(__name__)


# ── LlamaIndex global settings ──────────────────────────────────────────────────

def configure_llama_settings() -> None:
    """Configure LlamaIndex global settings once per indexer run."""
    LlamaSettings.node_parser = TokenTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separator="\n",
    )
    LlamaSettings.chunk_size = CHUNK_SIZE
    LlamaSettings.embed_model = get_embed_model()
    LlamaSettings.batch_size = BATCH_SIZE
    logger.info("LlamaIndex settings configured (chunk=%d, overlap=%d)", CHUNK_SIZE, CHUNK_OVERLAP)


# ── ChromaDB helpers ────────────────────────────────────────────────────────────

def get_chroma_client() -> chromadb.HttpClient:
    settings = chromadb.Settings(
        chroma_api_impl="rest",
        chroma_server_host=CHROMA_HOST,
        chroma_server_http_port=CHROMA_PORT,
        anonymized_telemetry=False,
    )
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT, settings=settings)
    client.heartbeat()
    logger.info("Connected to ChromaDB at %s:%s", CHROMA_HOST, CHROMA_PORT)
    return client


def get_or_create_collection(client: chromadb.HttpClient, name: str):
    try:
        col = client.get_collection(name=name)
        logger.info("Found existing collection '%s'", name)
    except Exception:
        col = client.create_collection(name=name)
        logger.info("Created new collection '%s'", name)
    return col


def compute_file_hash(file_path: str) -> str:
    """Compute SHA256 hash of file content."""
    sha256 = hashlib.sha256()
    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()
    except Exception as exc:
        logger.error("Failed to hash %s: %s", file_path, exc)
        return ""


def get_indexed_doc_map(collection) -> dict[str, dict]:
    """Return {filename: {last_modified, hash}} for all already-indexed documents."""
    try:
        results = collection.get(include=["metadatas"], limit=None)
        return {
            meta["filename"]: {
                "last_modified": meta.get("last_modified", 0),
                "file_hash": meta.get("file_hash", ""),
            }
            for meta in results["metadatas"]
            if "filename" in meta
        }
    except Exception as exc:
        logger.warning("Could not fetch existing index map: %s", exc)
        return {}


# ── File helpers ────────────────────────────────────────────────────────────────

def scan_directory(base_path: str) -> List[str]:
    """Walk *base_path* and return paths of all supported files."""
    paths: List[str] = []
    if not os.path.exists(base_path):
        logger.error("Data directory does not exist: %s", base_path)
        return paths
    for root, _dirs, files in os.walk(base_path):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in SUPPORTED_EXTENSIONS:
                paths.append(os.path.join(root, fname))
            else:
                logger.debug("Skipping unsupported file: %s", fname)
    logger.info("Found %d supported file(s) in %s", len(paths), base_path)
    return paths


def load_file(file_path: str) -> Optional[str]:
    """Load a single file and return its text content, or None on failure."""
    try:
        size = os.path.getsize(file_path)
        if size > MAX_FILE_SIZE_BYTES:
            logger.warning("Skipping large file (%d bytes): %s", size, file_path)
            return None

        ext = os.path.splitext(file_path)[1].lower()

        # ── PDF ──────────────────────────────────────────────────────────────
        if ext == ".pdf":
            return _load_pdf(file_path)

        # ── DOCX ─────────────────────────────────────────────────────────────
        if ext == ".docx":
            try:
                from llama_index.readers.file import DocxReader
                docs = DocxReader().load_data(file=file_path)
                content = "\n\n".join(d.text for d in docs)
                return _truncate(content)
            except Exception as exc:
                logger.warning("DocxReader failed for %s: %s", file_path, exc)

        # ── Excel ─────────────────────────────────────────────────────────────
        if ext in {".xlsx", ".xls"}:
            try:
                from llama_index.readers.file import PandasExcelReader
                docs = PandasExcelReader().load_data(file=file_path)
                content = "\n\n".join(d.text for d in docs)
                return _truncate(content)
            except Exception as exc:
                logger.warning("PandasExcelReader failed for %s: %s", file_path, exc)

        # ── Plain text / markdown / CSV / JSON ─────────────────────────────
        with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
            return _truncate(fh.read())

    except Exception as exc:
        logger.error("Failed to load %s: %s", file_path, exc)
        return None


def _load_pdf(file_path: str) -> Optional[str]:
    """Try multiple PDF backends in order of preference."""
    # 1. LlamaIndex PDFReader
    try:
        from llama_index.readers.file import PDFReader
        docs = PDFReader().load_data(file=file_path)
        return _truncate("\n\n".join(d.text for d in docs))
    except Exception:
        pass

    # 2. PyMuPDF (fitz)
    try:
        import fitz  # type: ignore
        content = ""
        with fitz.open(file_path) as doc:
            for page in doc:
                content += page.get_text() + "\n"
                if len(content) > MAX_CONTENT_CHARS:
                    break
        if content.strip():
            return _truncate(content)
    except Exception:
        pass

    # 3. PyPDF2
    try:
        import PyPDF2  # type: ignore
        content = ""
        with open(file_path, "rb") as fh:
            reader = PyPDF2.PdfReader(fh)
            for page in reader.pages:
                content += (page.extract_text() or "") + "\n"
                if len(content) > MAX_CONTENT_CHARS:
                    break
        if content.strip():
            return _truncate(content)
    except Exception:
        pass

    logger.error("All PDF loaders failed for %s", file_path)
    return None


def _truncate(text: str) -> str:
    if len(text) > MAX_CONTENT_CHARS:
        return text[:MAX_CONTENT_CHARS] + "\n[Content truncated due to size]"
    return text


# ── Core indexing logic ─────────────────────────────────────────────────────────

async def index_all_files(data_dir: str = DATA_DIR) -> None:
    """
    Main entry-point with locking and state tracking.
    """
    # FIX 2: Ensure ALL tables (including index_state) exist before querying them.
    # db-init only creates chat_messages; the indexer must own its own table setup.
    create_tables()
    logger.info("Database tables verified/created by indexer.")

    # ── Acquire lock ────────────────────────────────────────────────────────
    lock = filelock.FileLock(INDEXING_LOCK_FILE, timeout=10)
    try:
        lock.acquire()
    except filelock.Timeout:
        logger.error("Another indexing process is running. Aborting.")
        return

    db_session = SessionLocal()

    # FIX 3: Declare `state` as None before the try block so the except clause
    # can always reference it safely, even if the error occurs before assignment.
    state: Optional[IndexState] = None

    try:
        # ── Mark as in_progress ─────────────────────────────────────────────
        state = db_session.query(IndexState).filter(
            IndexState.collection_name == CHROMA_COLLECTION_NAME
        ).first()
        if state is None:
            state = IndexState(collection_name=CHROMA_COLLECTION_NAME)
            db_session.add(state)

        state.indexing_status = "in_progress"
        state.last_attempted_index = datetime.now(timezone.utc)
        db_session.commit()

        # ── Configure and index ─────────────────────────────────────────────
        configure_llama_settings()
        client = get_chroma_client()
        collection = get_or_create_collection(client, CHROMA_COLLECTION_NAME)
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        all_paths = scan_directory(data_dir)
        if not all_paths:
            logger.warning("No supported files found in %s", data_dir)
            state.indexing_status = "success"
            state.total_indexed_files = 0
            db_session.commit()
            return

        indexed_map = get_indexed_doc_map(collection)
        logger.info("%d file(s) already in the index.", len(indexed_map))

        # ── Improved change detection: check both mtime and hash ────────────
        to_process = []
        for path in all_paths:
            basename = os.path.basename(path)
            if basename not in indexed_map:
                to_process.append(path)
            else:
                cached = indexed_map[basename]
                current_mtime = os.path.getmtime(path)
                # Re-index if mtime changed OR hash missing (first run)
                if (current_mtime > cached["last_modified"] or
                        not cached.get("file_hash")):
                    to_process.append(path)
                    logger.info("File changed (or hash missing): %s", basename)

        if not to_process:
            logger.info("Index is up to date — no files need processing.")
            state.indexing_status = "success"
            db_session.commit()
            return

        logger.info("%d file(s) to index.", len(to_process))
        documents: List[Document] = []

        for path in tqdm(to_process, desc="Loading files"):
            content = load_file(path)
            if content and content.strip():
                file_hash = compute_file_hash(path)
                documents.append(
                    Document(
                        text=content,
                        metadata={
                            "filename": os.path.basename(path),
                            "last_modified": os.path.getmtime(path),
                            "file_hash": file_hash,
                            "file_path": path,
                        },
                    )
                )

        if not documents:
            logger.warning("No documents loaded — index unchanged.")
            state.indexing_status = "success"
            db_session.commit()
            return

        logger.info("Inserting %d document(s) into ChromaDB…", len(documents))
        index: Optional[VectorStoreIndex] = None

        for i in range(0, len(documents), MAX_DOCUMENTS_PER_BATCH):
            batch = documents[i: i + MAX_DOCUMENTS_PER_BATCH]
            logger.info(
                "Batch %d/%d (%d doc(s))",
                i // MAX_DOCUMENTS_PER_BATCH + 1,
                -(-len(documents) // MAX_DOCUMENTS_PER_BATCH),
                len(batch),
            )
            try:
                if index is None:
                    index = VectorStoreIndex.from_documents(
                        batch,
                        storage_context=storage_context,
                        embed_model=LlamaSettings.embed_model,
                        show_progress=True,
                        use_async=False,
                    )
                else:
                    for doc in batch:
                        index.insert(doc)
                        await asyncio.sleep(0.05)
                gc.collect()
            except Exception as exc:
                logger.error("Batch error: %s", exc)
                state.indexing_status = "failed"
                state.error_message = str(exc)
                db_session.commit()
                raise

        # ── Mark as success ─────────────────────────────────────────────────
        state.indexing_status = "success"
        state.last_successful_index = datetime.now(timezone.utc)
        state.total_indexed_files = len(indexed_map) + len(documents)
        state.error_message = None
        db_session.commit()
        logger.info("Indexing complete. %d total files indexed.", state.total_indexed_files)

    except Exception as exc:
        logger.error("Indexing failed: %s", exc)
        # FIX 3 (continued): Guard against state being None if the error
        # occurred before the first DB query (e.g. ChromaDB unreachable).
        if state is not None:
            state.indexing_status = "failed"
            state.error_message = str(exc)
            db_session.commit()
        raise
    finally:
        db_session.close()
        lock.release()


# ── CLI entry-point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    asyncio.run(index_all_files())