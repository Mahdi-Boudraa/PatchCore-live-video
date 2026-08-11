# Use official PyTorch slim image as the base
FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

# Install system dependencies required for OpenCV and system builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set working directory inside container
WORKDIR /app

# Copy requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and project modules into container
COPY src/ ./src/
COPY live_video.py .
COPY thresholds.json .

# Create directory for mounting local memory bank files or output results
RUN mkdir -p /app/memory_banks /app/results

# Default command to verify container environment
CMD ["python", "live_video.py"]
