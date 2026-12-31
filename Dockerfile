FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SUMO_HOME=/usr/share/sumo \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PORT=8085

# Install Eclipse SUMO (headless) and minimal runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    sumo \
    sumo-tools \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.server.txt .
RUN pip install --no-cache-dir -r requirements.server.txt

COPY . .

EXPOSE 8085

CMD ["sh", "-c", "exec uvicorn dashboard.main:app --host 0.0.0.0 --port ${PORT:-8085}"]
