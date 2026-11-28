FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY data ./data
ENV PYTHONPATH=/app/src
RUN python -m egyptian_nlp.train
EXPOSE 8000
CMD ["uvicorn", "egyptian_nlp.serve:app", "--host", "0.0.0.0", "--port", "8000"]
