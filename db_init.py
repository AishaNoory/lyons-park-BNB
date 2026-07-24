"""
db_init.py — One-off database initialisation script for the Lyons Park BNB Agent.

Connects to PostgreSQL, creates the chatdb database if absent,
creates all required tables, and runs a smoke test.

Usage:
    python db_init.py
"""

from __future__ import annotations

import asyncio
import logging
import sys
import uuid
from datetime import datetime, timezone

import asyncpg
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from config import (
    DATABASE_URL,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Admin URL targets the built-in 'postgres' database so we can create chatdb
ADMIN_DATABASE_URL = (
    f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
    f"@{POSTGRES_HOST}:{POSTGRES_PORT}/postgres"
)


# ── Step 1: create database ────────────────────────────────────────────────────

def create_database_if_absent() -> None:
    """Create *chatdb* if it does not yet exist."""
    try:
        admin_engine = create_engine(
            ADMIN_DATABASE_URL,
            isolation_level="AUTOCOMMIT",   # DDL requires autocommit
        )
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": POSTGRES_DB},
            ).fetchone()

            if exists:
                logger.info("Database '%s' already exists.", POSTGRES_DB)
            else:
                # identifiers cannot be parameterised in PostgreSQL DDL
                conn.execute(text(f'CREATE DATABASE "{POSTGRES_DB}"'))
                logger.info("Database '%s' created.", POSTGRES_DB)

        admin_engine.dispose()

    except SQLAlchemyError as exc:
        logger.error("Error creating database: %s", exc)
        sys.exit(1)


# ── Step 2: create tables ──────────────────────────────────────────────────────

_CREATE_SQL = """
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

CREATE TABLE IF NOT EXISTS chat_messages (
    message_id    UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id    UUID NOT NULL,
    user_message  TEXT,
    system_message TEXT,
    role          VARCHAR(20) NOT NULL
                  CHECK (role IN ('user', 'assistant')),
    timestamp     TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT check_message_content CHECK (
        (role = 'user'      AND user_message IS NOT NULL) OR
        (role = 'assistant' AND user_message IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS idx_chat_session_id ON chat_messages(session_id);
CREATE INDEX IF NOT EXISTS idx_chat_timestamp  ON chat_messages(timestamp);
CREATE INDEX IF NOT EXISTS idx_chat_role       ON chat_messages(role);
"""


def create_tables() -> None:
    """Create the chat_messages table and its indexes."""
    try:
        engine = create_engine(DATABASE_URL)
        with engine.connect() as conn:
            conn.execute(text(_CREATE_SQL))
            conn.commit()
        engine.dispose()
        logger.info("Tables and indexes verified / created.")
    except SQLAlchemyError as exc:
        logger.error("Error creating tables: %s", exc)
        sys.exit(1)


# ── Step 3: smoke test ─────────────────────────────────────────────────────────

async def smoke_test() -> None:
    """Insert a test row, verify it exists, then delete it."""
    try:
        conn = await asyncpg.connect(DATABASE_URL)

        version = await conn.fetchval("SELECT version()")
        logger.info("PostgreSQL version: %s", version)

        table_exists = await conn.fetchval(
            "SELECT EXISTS ("
            "  SELECT FROM information_schema.tables"
            "  WHERE table_name = 'chat_messages'"
            ")"
        )
        if not table_exists:
            logger.error("chat_messages table not found after creation — aborting.")
            await conn.close()
            sys.exit(1)

        # Insert and delete a test record
        test_session = uuid.uuid4()
        test_id = await conn.fetchval(
            """
            INSERT INTO chat_messages (session_id, user_message, role, timestamp)
            VALUES ($1, $2, 'user', $3)
            RETURNING message_id
            """,
            test_session,
            "Smoke test message",
            datetime.now(timezone.utc),
        )
        await conn.execute("DELETE FROM chat_messages WHERE message_id = $1", test_id)
        logger.info("Smoke test passed (inserted and removed row %s).", test_id)

        await conn.close()

    except Exception as exc:
        logger.error("Smoke test failed: %s", exc)
        sys.exit(1)


# ── Main ────────────────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("Starting database initialisation…")

    logger.info("Step 1/3 — ensuring database exists…")
    create_database_if_absent()

    logger.info("Step 2/3 — creating tables…")
    create_tables()

    logger.info("Step 3/3 — running smoke test…")
    asyncio.run(smoke_test())

    logger.info("Database initialisation complete.")
    print(
        "\n" + "=" * 50
        + "\nDATABASE READY"
        + f"\n  URL:      {DATABASE_URL}"
        + f"\n  Host:     {POSTGRES_HOST}:{POSTGRES_PORT}"
        + f"\n  Database: {POSTGRES_DB}"
        + f"\n  User:     {POSTGRES_USER}"
        + "\n  Tables:   chat_messages"
        + "\n" + "=" * 50
    )


if __name__ == "__main__":
    main()