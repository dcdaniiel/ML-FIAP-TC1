FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CHURN_MODEL_PATH=/app/models/model.joblib \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Instala dependências primeiro para aproveitar o cache de camadas do Docker
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Copia o pacote produtivo e os artefatos do modelo campeão
COPY src/ ./src/
COPY models/ ./models/
RUN uv sync --frozen --no-dev

# Executa como usuário não-root (inclui /mlflow e /app/store para persistência)
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /mlflow /app/store \
    && chown -R appuser:appuser /app /mlflow
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "churn.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
