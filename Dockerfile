FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app

# Dépendances d'abord : cette couche n'est refaite que si le verrou change.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY prompts ./prompts
COPY scripts/setup_ocr.py ./scripts/setup_ocr.py
COPY data/corpus ./data/corpus
COPY data/source ./data/source
COPY data/users.json data/maintenance_seed.json ./data/
COPY .streamlit ./.streamlit
COPY app.py ./
RUN uv sync --frozen --no-dev && python scripts/setup_ocr.py \
    && useradd --create-home --uid 10001 maintidoc \
    && mkdir -p data/extracted data/uploads state /home/maintidoc/.cache/huggingface models/reranker \
    && chown -R maintidoc data/extracted data/uploads state /home/maintidoc/.cache models

USER maintidoc
EXPOSE 8000 8501
CMD ["uvicorn", "--factory", "maintidoc.api:build", "--host", "0.0.0.0", "--port", "8000"]
