"""
main.py — FastAPI app for Lyons Park BNB Agent.
Workers only READ from ChromaDB; all indexing is handled by indexer.py.
This removes duplicate heavy initialization across Uvicorn workers.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from llama_index.core.agent.workflow import FunctionAgent
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.orm import Session

from agent import build_agent, build_query_engine
from config import LOGFIRE_TOKEN, OPENAI_API_KEY
from db import ChatMessage, SessionLocal, create_tables, get_db
from memory import (
    add_to_context,
    clear_session,
    get_context_string,
    get_or_create_memory,
)
from sources import Source, extract_sources

logger = logging.getLogger(__name__)

# ── Global agent (one per worker, created at startup) ──────────────────────────
_agent: Optional[FunctionAgent] = None
_app_start_time: Optional[datetime] = None


# ── Lifespan ────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: connect to the pre-built ChromaDB index and create the agent.
    No file scanning, no embedding, no indexing.
    """
    global _agent, _app_start_time
    _app_start_time = datetime.now(timezone.utc)

    if not OPENAI_API_KEY:
        logger.error("OPENAI_API_KEY is not set — agent will not be available.")
        yield
        return

    try:
        # Ensure DB tables exist (idempotent)
        create_tables()

        # Build query engine from existing ChromaDB collection
        logger.info("Connecting to ChromaDB index…")
        query_engine = await build_query_engine()

        if query_engine is None:
            logger.warning(
                "No ChromaDB collection found. "
                "Run 'python indexer.py' to build the index, then restart the API."
            )
            _agent = None
        else:
            _agent = await build_agent(query_engine)
            if _agent:
                logger.info("Agent is ready.")
            else:
                logger.error("Agent creation failed.")

    except Exception as exc:
        logger.error("Startup error: %s", exc)
        _agent = None

    yield  # app runs here

    # Shutdown
    if _agent and hasattr(_agent, "memory"):
        try:
            _agent.memory.clear()
        except Exception:
            pass
    logger.info("Business Listing API shutting down.")


# ── App ─────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Lyons Park BNB Agent",
    version="1.0.0",
    description="AI-powered assistant for Lyons Park BNB property information, amenities, pricing, and booking.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# # ── Optional Logfire instrumentation ───────────────────────────────────────────

# if LOGFIRE_TOKEN:
#     try:
#         import logfire
#         logfire.configure(token=LOGFIRE_TOKEN)
#         logfire.instrument_fastapi(app, capture_headers=True)
#         logfire.instrument_openai()
#         logger.info("Logfire instrumentation enabled.")
#     except Exception as exc:
#         logger.warning("Logfire setup failed: %s", exc)


# ── Pydantic models ─────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    user_message: str = Field(..., min_length=1, alias="message")
    system_message: Optional[str] = None
    session_id: Optional[str] = None
    timestamp: Optional[datetime] = None
    force_update: Optional[bool] = False  # kept for API compatibility; no-op now

    model_config = ConfigDict(
        populate_by_name=True,
        str_strip_whitespace=True,
        extra="ignore",
        json_schema_extra={
            "example": {
                "message": "How much is the BNB per night?",
                "session_id": "123e4567-e89b-12d3-a456-426614174000",
            }
        },
    )

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, v: Optional[str]) -> Optional[str]:
        if v and v.strip():
            try:
                uuid.UUID(v)
            except ValueError:
                pass  # accept non-UUID strings too
            return v.strip()
        return v

    @field_validator("user_message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Message cannot be empty.")
        return v.strip()


class ChatResponse(BaseModel):
    response: str
    sources: List[Source] = []
    session_id: str
    timestamp: str
    request_id: str
    status: str
    message_id: str


class ChatHistoryMessage(BaseModel):
    message_id: str
    session_id: str
    user_message: Optional[str] = None
    system_message: Optional[str] = None
    role: str
    timestamp: datetime


class ChatHistoryResponse(BaseModel):
    session_id: str
    messages: List[ChatHistoryMessage]
    total_messages: int
    created_at: Optional[datetime] = None
    last_updated: Optional[datetime] = None


class SystemStatusResponse(BaseModel):
    status: str
    agent_initialized: bool
    uptime_seconds: Optional[float] = None


class ErrorDetail(BaseModel):
    field: str
    message: str
    input_value: Any = None


class ValidationErrorResponse(BaseModel):
    error: str = "Validation Error"
    details: List[ErrorDetail]
    request_body: Optional[Dict[str, Any]] = None


# ── Custom validation error handler ────────────────────────────────────────────

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    body = None
    try:
        raw = await request.body()
        if raw:
            import json
            body = json.loads(raw.decode())
    except Exception:
        pass

    details = [
        ErrorDetail(
            field=" -> ".join(str(loc) for loc in e["loc"]),
            message=e["msg"],
            input_value=e.get("input"),
        )
        for e in exc.errors()
    ]
    logger.error("Validation error: %s | body: %s", exc.errors(), body)
    return JSONResponse(
        status_code=422,
        content=ValidationErrorResponse(details=details, request_body=body).model_dump(),
    )


# ── DB helpers ──────────────────────────────────────────────────────────────────

def _add_message(
    db: Session,
    session_id: str,
    role: str,
    user_message: Optional[str] = None,
    system_message: Optional[str] = None,
) -> str:
    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError:
        session_uuid = uuid.uuid4()

    msg = ChatMessage(
        message_id=uuid.uuid4(),
        session_id=session_uuid,
        user_message=user_message,
        system_message=system_message,
        role=role,
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return str(msg.message_id)


def _get_history(db: Session, session_id: str) -> List[ChatMessage]:
    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError:
        return []
    return (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_uuid)
        .order_by(ChatMessage.timestamp)
        .all()
    )


# ── Endpoints ───────────────────────────────────────────────────────────────────

@app.get("/")
async def welcome():
    return {
        "message": "Welcome to the Lyons-Park BNB Bot! Please refer to the documentation for usage details.",
        "version": "1.0.0",
        "status": "running",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoints": {
            "chat": "POST /chat/",
            "history": "GET /chat/history/{session_id}",
            "sessions": "GET /chat/sessions",
            "delete_history": "DELETE /chat/history/{session_id}",
            "clear_memory": "DELETE /chat/memory/{session_id}",
            "status": "GET /system/status",
        },
    }


@app.post("/chat/", response_model=ChatResponse)
async def chat(request: ChatRequest, db: Session = Depends(get_db)):
    if _agent is None:
        return ChatResponse(
            response=(
                "I'm not fully initialised yet. "
                "Please ensure the index has been built (run indexer.py) "
                "and that the service has restarted."
            ),
            session_id=request.session_id or str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            request_id=str(uuid.uuid4()),
            status="agent_not_initialized",
            message_id=str(uuid.uuid4()),
        )

    try:
        async with asyncio.timeout(60):
            session_id = request.session_id or str(uuid.uuid4())
            request.timestamp = request.timestamp or datetime.now(timezone.utc)

            # Normalise session_id for DB (must be UUID)
            try:
                db_session_id = str(uuid.UUID(session_id))
            except ValueError:
                db_session_id = str(uuid.uuid4())

            # Persist and track user message
            _add_message(db, db_session_id, "user",
                         user_message=request.user_message,
                         system_message=request.system_message)
            add_to_context(session_id, "user", request.user_message)

            # Build prompt with rolling context
            context = get_context_string(session_id)
            prefix = f"Previous conversation:\n{context}\n\n" if context else ""
            if request.system_message:
                full_prompt = f"{prefix}System: {request.system_message}\nUser: {request.user_message}"
            else:
                full_prompt = f"{prefix}User: {request.user_message}"

            logger.info("Session %s | %s…", session_id, request.user_message[:80])

            response = await asyncio.wait_for(_agent.run(full_prompt), timeout=45)
            response_text = str(response)

            sources = extract_sources(response_text)
            main_content = (
                response_text.split("Sources:")[0].strip()
                if "Sources:" in response_text
                else response_text
            )

            add_to_context(session_id, "assistant", main_content)
            bot_msg_id = _add_message(db, db_session_id, "assistant",
                                      user_message=main_content)

            return ChatResponse(
                response=main_content,
                sources=sources,
                session_id=session_id,
                timestamp=datetime.now(timezone.utc).isoformat(),
                request_id=str(uuid.uuid4()),
                status="success",
                message_id=bot_msg_id,
            )

    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Response timeout.")
    except HTTPException:
        raise
    except Exception as exc:
        err_id = str(uuid.uuid4())
        logger.error("Chat error %s: %s", err_id, exc)
        raise HTTPException(status_code=500, detail=f"Internal error — ref {err_id}")


@app.delete("/chat/memory/{session_id}")
async def clear_memory(session_id: str):
    clear_session(session_id)
    return {"message": f"Memory cleared for session {session_id}",
            "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/system/status", response_model=SystemStatusResponse)
async def system_status():
    uptime = None
    if _app_start_time:
        uptime = (datetime.now(timezone.utc) - _app_start_time).total_seconds()
    return SystemStatusResponse(
        status="healthy" if _agent is not None else "unhealthy",
        agent_initialized=_agent is not None,
        uptime_seconds=uptime,
    )


@app.get("/chat/history/{session_id}", response_model=ChatHistoryResponse)
async def get_history(session_id: str, db: Session = Depends(get_db)):
    try:
        uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="session_id must be a valid UUID.")

    messages = _get_history(db, session_id)
    if not messages:
        raise HTTPException(status_code=404,
                            detail=f"No history for session {session_id}.")

    return ChatHistoryResponse(
        session_id=session_id,
        messages=[
            ChatHistoryMessage(
                message_id=str(m.message_id),
                session_id=str(m.session_id),
                user_message=m.user_message,
                system_message=m.system_message,
                role=m.role,
                timestamp=m.timestamp,
            )
            for m in messages
        ],
        total_messages=len(messages),
        created_at=messages[0].timestamp,
        last_updated=messages[-1].timestamp,
    )


@app.get("/chat/sessions", response_model=List[Dict[str, Any]])
async def list_sessions(db: Session = Depends(get_db)):
    rows = db.query(ChatMessage.session_id).distinct().all()
    sessions = []
    for (sid,) in rows:
        sid_str = str(sid)
        msgs = _get_history(db, sid_str)
        sessions.append({
            "session_id": sid_str,
            "total_messages": len(msgs),
            "created_at": msgs[0].timestamp if msgs else None,
            "last_updated": msgs[-1].timestamp if msgs else None,
        })
    return sessions


@app.delete("/chat/history/{session_id}")
async def delete_history(session_id: str, db: Session = Depends(get_db)):
    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="session_id must be a valid UUID.")

    count = db.query(ChatMessage).filter(
        ChatMessage.session_id == session_uuid
    ).count()
    if not count:
        raise HTTPException(status_code=404,
                            detail=f"No history for session {session_id}.")

    db.query(ChatMessage).filter(ChatMessage.session_id == session_uuid).delete()
    db.commit()
    return {
        "message": f"Deleted {count} message(s) for session {session_id}",
        "session_id": session_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/system/index-status")
async def index_status(db: Session = Depends(get_db)):
    """Check the current indexing state."""
    from db import IndexState
    state = db.query(IndexState).filter(
        IndexState.collection_name == CHROMA_COLLECTION_NAME
    ).first()
    
    if not state:
        return {
            "status": "never_indexed",
            "last_successful_index": None,
            "last_attempted_index": None,
            "total_indexed_files": 0,
        }
    
    return {
        "status": state.indexing_status,
        "last_successful_index": state.last_successful_index.isoformat() if state.last_successful_index else None,
        "last_attempted_index": state.last_attempted_index.isoformat() if state.last_attempted_index else None,
        "total_indexed_files": state.total_indexed_files,
        "error_message": state.error_message,
    }


@app.post("/system/reindex")
async def trigger_reindex(db: Session = Depends(get_db)):
    """Manually trigger a re-index (async, non-blocking)."""
    from subprocess import Popen, DEVNULL
    import sys
    
    try:
        # Start indexer in background (non-blocking)
        Popen([sys.executable, "indexer.py"], 
              stdout=DEVNULL, 
              stderr=DEVNULL)
        return {
            "message": "Re-indexing started in background",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to start re-indexing: {str(exc)}"
        )