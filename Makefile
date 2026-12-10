.PHONY: setup run index test lint qdrant

setup:
	uv sync --extra dev

run:
	PYTHONPATH=src uv run streamlit run app.py

index:
	PYTHONPATH=src uv run python -m maintidoc.cli index data/source/unicef_bulgaria_annual_report_2024.pdf

test:
	uv run pytest

lint:
	uv run ruff check .

qdrant:
	docker compose up -d qdrant

