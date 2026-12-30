FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_NO_CACHE=1 \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/hf_cache

WORKDIR /app

RUN pip install --no-cache-dir uv==0.11.32

# Dependencies first (cached layer), from the lock file, CPU-only torch.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --extra cpu --no-install-project

COPY src ./src
COPY data/kb ./data/kb
COPY data/kb_shop ./data/kb_shop
RUN uv sync --frozen --no-dev --extra cpu

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /hf_cache /app/data/index /app/data/llm_cache /app/logs \
    && chown -R app:app /hf_cache /app/data /app/logs
USER app

EXPOSE 8000
CMD ["python", "-m", "service.serve", "--host", "0.0.0.0", "--port", "8000"]
