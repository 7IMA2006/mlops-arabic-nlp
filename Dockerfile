FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --uid 10001 --create-home runner
COPY src ./src
COPY data/seed ./data/seed
COPY scripts/container_smoke.py ./scripts/container_smoke.py
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ENLP_MODEL_DIR=/tmp/models ENLP_MLFLOW_URI=sqlite:////tmp/mlflow.db MLFLOW_ENABLE_TELEMETRY=false DO_NOT_TRACK=true
USER 10001
WORKDIR /tmp
EXPOSE 8000
# No training or promotion at build/start. Mount an explicitly trusted approved
# serving model; health remains 503 until that model passes interface smoke.
CMD ["uvicorn", "egyptian_nlp.serve:app", "--host", "0.0.0.0", "--port", "8000"]
