FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Default: run the full self-check (tests incl. mutation tests), then generate and validate a fresh task set.
CMD ["sh", "-c", "python -m pytest -q && python -m gaugebench.generate --n 150 --seed 2026 --out runs/docker && cat runs/docker/generation_log.json"]
