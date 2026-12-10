from __future__ import annotations

import argparse
from pathlib import Path

from maintidoc.config import settings
from maintidoc.indexing import DocumentIndexer
from maintidoc.workflow import DocumentWorkflow


def index_pdf(pdf_path: Path) -> None:
    def progress(message: str, value: float) -> None:
        print(f"[{value:>5.0%}] {message}")

    stats = DocumentIndexer(settings).index(pdf_path, progress)
    print(stats.model_dump_json(indent=2))


def ask_question(question: str) -> None:
    result = DocumentWorkflow(settings).ask(question)
    print(result.answer)
    print(f"\nStatut : {result.status.value}")
    if result.route:
        print(f"Route : {result.route.value}")
    if result.clarification_question:
        print(f"Clarification : {result.clarification_question}")
    if result.sources:
        print("\nSources :")
        for source in result.sources:
            print(f"- {source.citation}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MAINTiDOC en ligne de commande")
    commands = parser.add_subparsers(dest="command", required=True)

    index_parser = commands.add_parser("index", help="Indexer un document PDF")
    index_parser.add_argument("pdf", type=Path)

    ask_parser = commands.add_parser("ask", help="Interroger les documents indexés")
    ask_parser.add_argument("question")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "index":
        index_pdf(args.pdf)
    else:
        ask_question(args.question)


if __name__ == "__main__":
    main()
