FROM python:3.13-slim
WORKDIR /app

# packages first: this layer stays in the cache when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# do not run as administrator
RUN useradd --create-home appuser && chown appuser /app
USER appuser

# put the embedding model into the image, so that the start is fast
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-small-en-v1.5')"

COPY --chown=appuser . .
EXPOSE 8000 8501
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
