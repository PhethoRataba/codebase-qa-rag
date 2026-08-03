FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for chromadb/onnxruntime
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY config.py .
COPY chunker.py .
COPY db.py .
COPY indexer.py .
COPY retriever.py .
COPY app.py .
COPY eval_golden_set.py .
COPY eval_retrieval.py .
COPY eval_llm.py .

# Create data directory
RUN mkdir -p /app/data

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
