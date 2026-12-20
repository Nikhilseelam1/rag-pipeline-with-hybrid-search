FROM python:3.11-slim

WORKDIR /app

# system deps needed by some ML libraries (torch, onnxruntime) at import time
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY data/raw/ data/raw/
COPY data/golden_qa.json data/golden_qa.json

# chroma index + bm25 corpus are generated at runtime and live in a
# mounted volume (see docker-compose.yml) rather than baked into the image
RUN mkdir -p data/chroma data/processed

EXPOSE 8000 8501

# overridden per-service in docker-compose.yml
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
