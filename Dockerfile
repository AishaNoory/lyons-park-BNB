# ── Build stage ────────────────────────────────────────────────────────────────
FROM python:3.11.11-bookworm AS builder

WORKDIR /app

# System deps needed for some Python packages (e.g. psycopg2-binary, cryptography)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential libssl-dev libffi-dev python3-dev && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Upgrade pip/wheel first for fastest subsequent installs
RUN pip install --no-cache-dir --upgrade pip wheel setuptools

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Runtime stage ───────────────────────────────────────────────────────────────
FROM python:3.11.11-slim-bookworm

WORKDIR /app

# Copy installed site-packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application source
COPY config.py     ./
COPY embeddings.py ./
COPY indexer.py    ./
COPY db.py         ./
COPY memory.py     ./
COPY sources.py    ./
COPY agent.py      ./
COPY main.py       ./
COPY db_init.py    ./

# Data directory — populated via Docker volume at runtime
RUN mkdir -p /app/Data

EXPOSE 8501

# 2 workers: safe now that no heavy model is loaded per worker.
# The TEI container handles embeddings; workers only make HTTP calls.
CMD ["uvicorn", "main:app", \
     "--host", "0.0.0.0", \
     "--port", "8501", \
     "--workers", "2", \
     "--timeout-keep-alive", "65"]