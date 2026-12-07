FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir fastapi uvicorn prometheus-client httpx

COPY node_agent.py .
COPY sample_ml_jobs/ ./sample_ml_jobs/

CMD uvicorn node_agent:app --host 0.0.0.0 --port ${NODE_PORT:-8001}
