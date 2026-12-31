.PHONY: setup corpus index api ui mlflow test lint

setup:
	uv sync --all-extras
	uv run python scripts/setup_ocr.py

corpus:
	uv run python scripts/generate_corpus.py

index:
	uv run python -m maintidoc.cli index-corpus

api:
	uv run uvicorn --factory maintidoc.api:build --port 8000

ui:
	uv run streamlit run app.py

mlflow:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .
