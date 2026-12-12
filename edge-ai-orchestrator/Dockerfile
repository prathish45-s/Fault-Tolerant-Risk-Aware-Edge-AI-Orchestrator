# syntax=docker/dockerfile:1
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    iproute2 \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY . .

# Expose orchestrator REST API and Streamlit dashboard ports
EXPOSE 8000 8501

ENV PYTHONUNBUFFERED=1

CMD ["python", "-m", "orchestrator.api.app"]
