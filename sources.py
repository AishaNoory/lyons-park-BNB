"""
sources.py — Extract source citations from an agent response string.
"""

from __future__ import annotations

import logging
import re
from typing import List

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class Source(BaseModel):
    document: str
    excerpt: str
    link: str = Field(pattern=r"^doc://.*")


def extract_sources(response_text: str) -> List[Source]:
    """
    Parse source citations from the agent's response.

    Supports three formats:
    1. A trailing "Sources:\\n<doc> | <excerpt>" block
    2. Inline bracketed citations like [Document Name]
    3. Inline parenthetical citations like (Document Name, p. 12)
       or (Document Name, p. X) where "X" is a placeholder page.
    """
    sources: List[Source] = []

    try:
        # ── Strategy 1: "Sources:" section ────────────────────────────────
        match = re.search(r"sources:\s*\n(.*)", response_text, re.IGNORECASE | re.DOTALL)
        if match:
            for line in match.group(1).strip().splitlines():
                line = line.strip()
                if "|" in line:
                    doc, excerpt = line.split("|", 1)
                    slug = doc.strip().lower().replace(" ", "_").replace("-", "_")
                    sources.append(
                        Source(
                            document=doc.strip(),
                            excerpt=excerpt.strip(),
                            link=f"doc://{slug}.pdf",
                        )
                    )

        # ── Strategy 2: inline [Citation] references ───────────────────────
        if not sources:
            for citation in re.findall(r"\[([^\]]{3,})\]", response_text):
                slug = citation.lower().replace(" ", "_")
                sources.append(
                    Source(
                        document=citation,
                        excerpt="Referenced in response",
                        link=f"doc://{slug}.pdf",
                    )
                )

        # ── Strategy 3: inline (Document Name, p. N) references ───────────
        if not sources:
            pattern = r"\(([^,()]+?),\s*p\.?\s*([A-Za-z0-9]+)\)"
            for doc_name, page in re.findall(pattern, response_text):
                doc_name = doc_name.strip()
                slug = doc_name.lower().replace(" ", "_").replace("-", "_")
                is_placeholder = not page.isdigit()
                excerpt = (
                    "Referenced in response (page not specified by model)"
                    if is_placeholder
                    else f"Referenced in response (p. {page})"
                )
                sources.append(
                    Source(
                        document=doc_name,
                        excerpt=excerpt,
                        link=f"doc://{slug}.pdf",
                    )
                )

    except Exception as exc:
        logger.warning("Source extraction failed: %s", exc)

    return sources