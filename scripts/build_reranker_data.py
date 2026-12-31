"""Construit les triplets (question, bon passage, négatif difficile) et contrôle les fuites.

Les passages sont les éléments réellement indexés. Les ensembles sont séparés par modèle
d'équipement, donc par document, et chaque ensemble a ses propres formulations de questions.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter

from maintidoc.config import settings
from maintidoc.extraction import MultimodalPDFExtractor
from maintidoc.indexing import corpus_documents
from maintidoc.models import ElementType

SEED = 2026
OUTPUT = settings.root_dir / "data" / "reranker"
SPLITS = {
    "train": ["PUMP-A", "PUMP-B", "PUMP-C", "CONVEYOR-A", "CONVEYOR-B", "CONVEYOR-C"],
    "validation": ["PUMP-D", "CONVEYOR-D"],
    "test": ["PUMP-E", "CONVEYOR-E"],
}
REVIEW_STATUS = "généré et contrôlé automatiquement, relecture humaine à faire"

# {s} : sujet, {m} : modèle. Trois formulations par ensemble, jamais partagées.
QUESTIONS = {
    "voyant": {
        "train": [
            "Que signifie le {s} de {m} ?",
            "Sur {m}, je vois un {s}, qu'est-ce que cela indique ?",
            "Quelle action effectuer quand {m} affiche un {s} ?",
        ],
        "validation": [
            "{m} : signification du {s} ?",
            "Le panneau de {m} montre un {s}. Pourquoi ?",
            "Comment réagir à un {s} sur {m} ?",
        ],
        "test": [
            "Un {s} vient de s'allumer sur {m}, quel est le problème ?",
            "À quoi correspond le {s} pour l'équipement {m} ?",
            "Que dois-je faire si le {s} apparaît sur {m} ?",
        ],
    },
    "alarme": {
        "train": [
            "Que signifie l'alarme {s} sur {m} ?",
            "{m} affiche le code {s}, quelle est la cause ?",
            "Quelle action est recommandée pour {s} sur {m} ?",
        ],
        "validation": [
            "Code {s} de {m} : explication ?",
            "Pourquoi {m} signale-t-il {s} ?",
            "Comment traiter le défaut {s} de {m} ?",
        ],
        "test": [
            "Le coffret de {m} indique {s}, de quoi s'agit-il ?",
            "Quel défaut se cache derrière {s} pour {m} ?",
            "Quelle intervention prévoir après un {s} sur {m} ?",
        ],
    },
    "caracteristique": {
        "train": [
            "Quelle est la valeur de {s} pour {m} ?",
            "{m} : {s} ?",
            "Je cherche la caractéristique « {s} » de {m}.",
        ],
        "validation": [
            "Combien vaut {s} sur {m} ?",
            "Donne-moi {s} concernant {m}.",
            "Quelle valeur le manuel de {m} donne-t-il pour {s} ?",
        ],
        "test": [
            "Peux-tu m'indiquer {s} de l'équipement {m} ?",
            "Pour régler {m}, quelle est la donnée {s} ?",
            "Selon la documentation, {s} de {m} est de combien ?",
        ],
    },
    "intervalle": {
        "train": [
            "Tous les combien faut-il faire : {s} sur {m} ?",
            "Quel est l'intervalle pour {s} de {m} ?",
            "Quand planifier {s} sur {m} ?",
        ],
        "validation": [
            "Périodicité prévue pour {s}, équipement {m} ?",
            "Après combien d'heures réaliser {s} sur {m} ?",
            "Fréquence de {s} pour {m} ?",
        ],
        "test": [
            "Au bout de quelle durée de fonctionnement prévoir {s} sur {m} ?",
            "Le plan préventif de {m} fixe quelle échéance pour {s} ?",
            "{s} : quelle fréquence sur {m} ?",
        ],
    },
    "symptome": {
        "train": [
            "Sur {m}, {s}. Quelle est la cause probable ?",
            "Pourquoi {s} avec {m} ?",
            "Dépannage {m} : {s}.",
        ],
        "validation": [
            "Que contrôler sur {m} lorsque {s} ?",
            "{m} : {s}, d'où vient la panne ?",
            "Quelle cause chercher si {s} sur {m} ?",
        ],
        "test": [
            "J'ai un souci avec {m} : {s}. Que vérifier en premier ?",
            "Origine la plus fréquente quand {s} sur {m} ?",
            "Aide au diagnostic de {m}, constat : {s}.",
        ],
    },
    "piece": {
        "train": [
            "Quelle est la référence de la pièce {s} pour {m} ?",
            "Référence {s} {m} ?",
            "Je dois commander : {s} pour {m}.",
        ],
        "validation": [
            "Quel code article pour {s} de {m} ?",
            "Sous quelle référence trouver {s} de {m} ?",
            "Pièce de rechange {m}, {s} : quel numéro ?",
        ],
        "test": [
            "Quel numéro de pièce faut-il demander pour {s} sur {m} ?",
            "Au magasin, comment identifier {s} destiné à {m} ?",
            "Donne la référence magasin de {s} monté sur {m}.",
        ],
    },
}


def split_of(model: str) -> str:
    return next(name for name, models in SPLITS.items() if model in models)


def extract_passages() -> list[dict]:
    extractor = MultimodalPDFExtractor(settings)
    passages = []
    for path, info in corpus_documents(settings):
        if not info.equipment_model or info.kind not in {"pdf", "scan", "contradiction"}:
            continue
        for element in extractor.extract(path, info)[0]:
            if element.element_type != ElementType.IMAGE:
                passages.append(
                    {
                        "id": f"{info.document_id}:{element.element_id}",
                        "document_id": info.document_id,
                        "model": info.equipment_model,
                        "text": element.content,
                    }
                )
    return passages


def contains(passage: dict, *values: str) -> bool:
    text = " ".join(passage["text"].casefold().split())
    return all(" ".join(value.casefold().split()) in text for value in values)


def build() -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    manifest = json.loads((settings.corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    passages = extract_passages()
    datasets: dict[str, list[dict]] = {name: [] for name in SPLITS}
    for fact in manifest["facts"]:
        if fact["kind"] not in QUESTIONS:
            continue
        split = split_of(fact["model"])
        positives = [
            p
            for p in passages
            if p["model"] == fact["model"] and contains(p, fact["subject"], fact["value"])
        ]
        if not positives:
            raise ValueError(f"Aucun passage ne contient le fait {fact['id']}")
        # Négatif difficile : même sujet, autre équipement du même ensemble.
        twins = [
            p
            for p in passages
            if p["model"] != fact["model"]
            and p["model"] in SPLITS[split]
            and contains(p, fact["subject"])
        ]
        same_model = [
            p for p in passages if p["model"] == fact["model"] and p not in positives
            and not contains(p, fact["value"])
        ]  # fmt: skip
        for number, template in enumerate(QUESTIONS[fact["kind"]][split]):
            negatives = twins if twins and number < 2 else same_model
            positive, negative = rng.choice(positives), rng.choice(negatives)
            datasets[split].append(
                {
                    "id": f"{fact['id']}:{number}",
                    "question": template.format(s=fact["subject"], m=fact["model"]),
                    "positive_id": positive["id"],
                    "positive": positive["text"],
                    "negative_id": negative["id"],
                    "negative": negative["text"],
                    "relevant_ids": [p["id"] for p in positives],
                    "answer": fact["value"],
                    "kind": fact["kind"],
                    "model": fact["model"],
                    "review": REVIEW_STATUS,
                }
            )
    check(datasets)
    (OUTPUT / "passages.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in passages), encoding="utf-8"
    )
    return datasets


def check(datasets: dict[str, list[dict]]) -> None:
    """Refuse toute question, tout document ou tout passage partagé entre deux ensembles."""

    def keys(rows: list[dict]) -> dict[str, set[str]]:
        used = [row[key] for row in rows for key in ("positive_id", "negative_id")]
        return {
            "questions": {row["question"].casefold() for row in rows},
            "documents": {passage.split(":")[0] for passage in used},
            "passages": {row[key] for row in rows for key in ("positive", "negative")},
        }

    contents = {name: keys(rows) for name, rows in datasets.items()}
    names = list(datasets)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            for kind in ("questions", "documents", "passages"):
                if shared := contents[first][kind] & contents[second][kind]:
                    raise ValueError(f"Fuite de {kind} entre {first} et {second} : {shared}")
    for rows in datasets.values():
        for row in rows:
            if row["negative_id"] in row["relevant_ids"]:
                raise ValueError(f"Négatif pertinent dans {row['id']}")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    datasets = build()
    for name, rows in datasets.items():
        path = OUTPUT / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
        print(f"{name} : {len(rows)} triplets, {dict(Counter(row['kind'] for row in rows))}")
    everything = [{"ensemble": name, **row} for name, rows in datasets.items() for row in rows]
    sample = random.Random(SEED).sample(everything, 100)
    fields = ["id", "ensemble", "question", "positive", "negative", "answer"]
    with (OUTPUT / "relecture_100.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream, [*fields, "question_correcte", "bon_passage_correct", "piege_correct",
                     "commentaire"], delimiter=";", extrasaction="ignore",
        )  # fmt: skip
        writer.writeheader()
        writer.writerows(sample)
    print(f"Total : {len(everything)} triplets. Aucune fuite détectée.")


if __name__ == "__main__":
    main()
