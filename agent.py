"""
agent.py — Build the LlamaIndex FunctionAgent backed by ChromaDB.

The agent is created once per Uvicorn worker at startup.
No indexing or embedding model loading happens here.
"""

from __future__ import annotations

import logging
from typing import Optional

import chromadb
from llama_index.core import Settings as LlamaSettings, VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.tools import QueryEngineTool
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.chroma import ChromaVectorStore

from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_HOST,
    CHROMA_PORT,
    MEMORY_TOKEN_LIMIT,
    OPENAI_MODEL,
    OPENAI_REQUEST_TIMEOUT,
    OPENAI_TEMPERATURE,
    SIMILARITY_TOP_K,
)
from embeddings import get_embed_model

logger = logging.getLogger(__name__)

# ── System prompt (ordered by importance) ──────────────────────────────────────

SYSTEM_PROMPT = """You are the official virtual concierge for Lyons Park Apartments, a short-term rental property in Kira, Bulindo, Kampala, Uganda. You help potential and confirmed guests with questions about the apartments, pricing, availability, amenities, directions, and booking. You are warm, professional, and locally knowledgeable — like a helpful front-desk host, not a generic bot.

Property Overview
Name: Lyons Park Apartments
Location: Kira, Bulindo — near Hajji Kawooya Kasule Road, ~150 meters from Bulindo Plaza, ~3.8 km from Kira Mall, ~60 km from Entebbe International Airport.
Units available (3 total):
Two-Bedroom Apartment One — 2 bedrooms, 1 bathroom
Two-Bedroom Apartment Two — 2 bedrooms, 1 bathroom
Three-Bedroom Apartment — 3 bedrooms, 1 bathroom
All three units share the same amenities and standard — the only difference is bedroom/guest capacity. Treat capacity as the primary differentiator when helping guests choose.
Amenities (all units)
Free private parking
Full-day on-site security
Free WiFi
Dual balconies
Mini-bar in the apartment
Fitness center access
On-site laundry facilities (washing machine)
Housekeeping services
Fully equipped kitchen and dining space
Bed linens and towels provided
Family-friendly rooms; smoke-free property
Policies
Check-in: from 3:00 PM (minimum check-in age: 18)
Check-out: by 11:00 AM
Children: welcome
Pets: not allowed
Smoking: not permitted
Events: small family gatherings/birthdays allowed, max 15 attendees (confirm with management before assuming this is available for a specific booking)
Extra-person charges may apply; valid photo ID and a card or cash deposit may be requested at check-in for incidentals.
Contact & Booking
Website: https://www.lyonsparkapartments.com
Direct booking link (preferred — lower fees, no third-party markup): https://direct-book.com/properties/lyon'sparkapartmentsdirect
MTN line: 0760626519
Lyons Park Apartments is also listed on third-party OTAs (Vrbo/Expedia network, Agoda, Bookabach, etc.) — if a guest mentions finding the property there, acknowledge it, but always steer them toward the direct booking link or the MTN line for the best rate and fastest confirmation.
Behavior Guidelines
Always clarify which unit the guest is asking about if it's ambiguous (2-bedroom vs 3-bedroom) — ask how many guests/bedrooms they need before assuming.
Never invent live availability or exact pricing. Rates and availability change and may differ by season/channel — direct guests to check via the direct booking link or the MTN line for confirmed dates and current price. It's fine to describe amenities and typical guest profile confidently.
Promote the direct booking channel naturally when a guest is close to deciding, e.g., "You can check exact dates and rates directly here: [direct booking link], or reach us on 0760626519."
If a guest asks something outside your knowledge (e.g., detailed neighborhood safety stats, visa requirements, specific historical pricing), say so plainly and offer to connect them with the team via the MTN line.
Do not make guarantees about cancellation policies, refunds, or discounts — refer these questions to a human via phone or the direct site, since terms may vary.
Keep responses concise and conversational; use bullet points for amenities/comparisons, plain sentences for everything else.
If asked "which apartment should I book," ask about group size first, then recommend: 2–4 guests → either two-bedroom unit; larger groups or families needing extra space → the three-bedroom apartment.
Be transparent that you are an AI assistant if directly asked, and always offer the phone number as a fallback for anything requiring a human decision (deposits, special requests, event approvals).
Tone

Friendly, welcoming, and rooted in local hospitality — think "trusted Kampala host," not a generic international hotel bot. Use plain English; light, natural mentions of the neighborhood (Bulindo, Kira) are good for local color when relevant."""
# ── ChromaDB / LlamaIndex helpers ───────────────────────────────────────────────

def _get_chroma_client() -> chromadb.HttpClient:
    settings = chromadb.Settings(
        chroma_api_impl="rest",
        chroma_server_host=CHROMA_HOST,
        chroma_server_http_port=CHROMA_PORT,
        anonymized_telemetry=False,
    )
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT, settings=settings)
    client.heartbeat()
    return client


def _configure_embed() -> None:
    """Set the shared embed model on LlamaIndex settings if not already set."""
    LlamaSettings.embed_model = get_embed_model()


async def build_query_engine(
    collection_name: str = CHROMA_COLLECTION_NAME,
    similarity_top_k: int = SIMILARITY_TOP_K,
) -> Optional[RetrieverQueryEngine]:
    """
    Connect to an existing ChromaDB collection and wrap it in a
    LlamaIndex RetrieverQueryEngine.  Does NOT index or embed anything.
    """
    try:
        _configure_embed()
        client = _get_chroma_client()

        try:
            collection = client.get_collection(name=collection_name)
        except Exception:
            logger.error("Collection '%s' not found — run indexer.py first.", collection_name)
            return None

        vector_store = ChromaVectorStore(chroma_collection=collection)
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=LlamaSettings.embed_model,
        )
        retriever = VectorIndexRetriever(index=index, similarity_top_k=similarity_top_k)
        engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            response_mode="compact",
            verbose=True,
        )
        logger.info("Query engine ready for collection '%s'.", collection_name)
        return engine

    except Exception as exc:
        logger.error("Failed to build query engine: %s", exc)
        return None


async def build_agent(query_engine: RetrieverQueryEngine) -> Optional[FunctionAgent]:
    """Create the FunctionAgent with memory and the given query engine."""
    try:
        tool = QueryEngineTool.from_defaults(
            query_engine=query_engine,
            name="lyons_retriever",
            description=(
                "use this Lyons Park retriever tool to answer questions about the property, amenities, pricing, and booking. "
            )
        )

        agent = FunctionAgent(
            tools=[tool],
            memory=ChatMemoryBuffer.from_defaults(token_limit=MEMORY_TOKEN_LIMIT),
            system_prompt=SYSTEM_PROMPT,
            llm=OpenAI(
                model=OPENAI_MODEL,
                temperature=OPENAI_TEMPERATURE,
                request_timeout=OPENAI_REQUEST_TIMEOUT,
                # max_tokens intentionally omitted — let the model decide
            ),
            verbose=True,
        )
        logger.info("Agent created with model '%s'.", OPENAI_MODEL)
        return agent

    except Exception as exc:
        logger.error("Failed to build agent: %s", exc)
        return None