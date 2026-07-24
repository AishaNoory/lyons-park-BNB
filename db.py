"""
db.py — SQLAlchemy models and session factory for the Lyons Park BNB Agent.
"""

from __future__ import annotations

import uuid
import logging
from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import Session, sessionmaker

from config import DATABASE_URL

logger = logging.getLogger(__name__)

# ── Engine ──────────────────────────────────────────────────────────────────────

engine = create_engine(
    DATABASE_URL,
    pool_size=5,
    max_overflow=10,
    pool_timeout=30,
    pool_recycle=3_600,
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ── Models ──────────────────────────────────────────────────────────────────────

class ChatMessage(Base):
    __tablename__ = "chat_messages"

    message_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    user_message = Column(Text, nullable=True)
    system_message = Column(Text, nullable=True)
    role = Column(String(20), nullable=False)   # "user" | "assistant"
    timestamp = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )


class IndexState(Base):
    __tablename__ = "index_state"
    
    id = Column(Integer, primary_key=True)
    collection_name = Column(String(255), nullable=False, unique=True, index=True)
    last_successful_index = Column(DateTime(timezone=True), nullable=True)
    last_attempted_index = Column(DateTime(timezone=True), nullable=True)
    indexing_status = Column(String(50), default="idle")  # idle, in_progress, success, failed
    error_message = Column(Text, nullable=True)
    total_indexed_files = Column(Integer, default=0)
    last_updated = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


# ── Helpers ─────────────────────────────────────────────────────────────────────

def create_tables() -> None:
    """Create all tables (idempotent)."""
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables verified / created.")
    except Exception as exc:
        logger.error("Failed to create database tables: %s", exc)
        raise


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: yields a DB session and closes it when done."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()