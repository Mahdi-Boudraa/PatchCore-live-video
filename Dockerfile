# Multi-stage build: reduce final image size
FROM python:3.10-slim AS builder

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

# Install build dependencies needed for torch and compiled packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy and pre-compile all dependencies
COPY requirements.txt .
RUN pip install --user --no-warn-script-location -r requirements.txt

# Runtime stage: minimal final image
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

# Install only runtime dependencies (no build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy pre-built Python packages from builder
COPY --from=builder /root/.local /root/.local

# Update PATH for locally installed packages
ENV PATH=/root/.local/bin:$PATH

# Copy application code
COPY src/ ./src/
COPY live_video.py .
COPY main.py .
COPY thresholds.json .

# Create required directories
RUN mkdir -p /app/memory_banks /app/results

# Health check for Flask web server
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5001/').read()" || exit 1

CMD ["python", "live_video.py"]
