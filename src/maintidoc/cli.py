from __future__ import annotations

import argparse
from pathlib import Path

from maintidoc.config import settings
from maintidoc.indexing import ALL_GROUPS, DocumentIndexer, uploaded_info
from maintidoc.security import UserDirectory
from maintidoc.storage import MetadataStore
from maintidoc.workflow import DocumentWorkflow


def _progress(message: str, value: float) -> None:
    print(f"[{value:>5.0%}] {message}", flush=True)


def index_pdf(path: Path, title: str, equipment_type: str, groups: list[str]) -> None:
    info = uploaded_info(path, title, equipment_type, groups)
    print(DocumentIndexer(settings).index(path, info, _progress).model_dump_json(indent=2))


def ask_question(question: str, username: str, image: Path | None) -> None:
    user = UserDirectory(settings.users_path).get(username)
    if user is None:
        raise SystemExit(f"Compte inconnu : {username}")
    workflow = DocumentWorkflow(settings, metadata=MetadataStore(settings.database_url))
    result = workflow.ask(question, user, image_path=image)
    print(result.answer)
    print(f"\nStatut : {result.status.value}")
    if result.clarification_question:
        print(f"Clarification : {result.clarification_question}")
    for item in result.uncertainties + result.security_notices:
        print(f"! {item}")
    for citation in result.citations:
        print(f"- {citation.document_id}, page {citation.page}, {citation.element_id}")
    print(f"Durée : {result.run['seconds']} s, {result.run['model_calls']} appels au modèle")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MAINTiDOC en ligne de commande (accès local)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index-corpus", help="Indexer le corpus synthétique et le rapport UNICEF")

    index_parser = commands.add_parser("index", help="Indexer un document PDF")
    index_parser.add_argument("pdf", type=Path)
    index_parser.add_argument("--title", default="")
    index_parser.add_argument("--equipment-type", default="general")
    index_parser.add_argument("--groups", nargs="+", choices=ALL_GROUPS, default=["responsables"])

    ask_parser = commands.add_parser("ask", help="Interroger les documents indexés")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--user", default="responsable")
    ask_parser.add_argument("--image", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "index-corpus":
        DocumentIndexer(settings).index_corpus(_progress)
    elif args.command == "index":
        index_pdf(args.pdf, args.title, args.equipment_type, args.groups)
    else:
        ask_question(args.question, args.user, args.image)


if __name__ == "__main__":
    main()
