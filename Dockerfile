FROM python:3.12-slim

# OpenMP runtime required by XGBoost on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DB_PATH=/app/data/predictions.db

# Install dependencies first for Docker layer caching.
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy only runtime serving files (excludes dataset, notebook, training scripts, tests).
COPY main.py features.py explain.py db.py metrics.json /app/
COPY artifacts/model_bundle.pkl /app/artifacts/model_bundle.pkl
COPY static /app/static

# Non-root user with writable SQLite data directory.
RUN useradd --create-home --shell /bin/sh appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# Shell form so $PORT expands properly on Render (defaults to 8000 locally).
CMD sh -c "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"
