"""Contrôle le reranker sur des questions du test reformulées librement par le modèle local.

Les questions du test sortent des mêmes gabarits que celles de l'entraînement. Ce contrôle mesure
donc si le gain tient quand la formulation change. Il ne sert pas à choisir une variante.
"""

from __future__ import annotations

import json
import random

import requests
from sentence_transformers import CrossEncoder
from train_reranker import DATA, OUTPUT, SEED, dense_candidates, embed, evaluate, read

from maintidoc.config import settings

QUESTIONS = DATA / "test_reformule.jsonl"
REPORT = settings.root_dir / "reports" / "reranker_reformulations.json"
PROMPT = """Réécris cette question comme un technicien pressé la poserait à l'oral à un collègue.
Change le vocabulaire et l'ordre des mots. Garde le même sens, le nom exact de l'équipement et les
codes. Réponds uniquement par la question.

Question : {question}"""


def paraphrase(question: str) -> str:
    response = requests.post(
        f"{settings.ollama_base_url}/api/chat",
        json={
            "model": settings.agent_model,
            "messages": [{"role": "user", "content": PROMPT.format(question=question)}],
            "think": False,
            "stream": False,
            "options": {"temperature": 0.7, "seed": SEED, "num_predict": 100},
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def main() -> None:
    if not QUESTIONS.exists():
        # Une seule question par fait, pour ne pas compter deux fois la même information.
        by_fact = {row["id"].rsplit(":", 1)[0]: row for row in read("test")}
        rows = random.Random(SEED).sample(list(by_fact.values()), min(60, len(by_fact)))
        rewritten = [
            {
                "id": row["id"],
                "original": row["question"],
                "question": paraphrase(row["question"]),
                "relevant_ids": row["relevant_ids"],
            }
            for row in rows
        ]
        QUESTIONS.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rewritten),
            encoding="utf-8",
        )
    rows, passages = read("test_reformule"), read("passages")
    candidates = dense_candidates(rows, passages, embed([p["text"] for p in passages]))
    results = {"sans_reranker": evaluate(rows, candidates, None)}
    for name, source in (("origine", settings.reranker_model), ("adapte", str(OUTPUT / "adapte"))):
        model = CrossEncoder(source, max_length=512, device="cpu")
        results[name] = evaluate(rows, candidates, model)
    report = {"questions": len(rows), "rewriter": settings.agent_model, "results": results}
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
