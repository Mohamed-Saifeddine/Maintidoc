"""Adapte le reranker, puis compare : sans reranker, modèle d'origine, modèle adapté.

La variante activée par défaut est choisie sur la validation. Le test ne sert qu'au rapport.
"""

from __future__ import annotations

import json
import os
import shutil
import time

import mlflow
import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import CrossEncoder
from sentence_transformers.cross_encoder import (
    CrossEncoderTrainer,
    CrossEncoderTrainingArguments,
)
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
from transformers import set_seed

from maintidoc.config import settings
from maintidoc.embeddings import OllamaTextEmbedder

SEED = 2026
CANDIDATES = settings.reranker_candidates
DATA = settings.root_dir / "data" / "reranker"
OUTPUT = settings.root_dir / "models" / "reranker"
REPORT = settings.root_dir / "reports" / "reranker.json"
PARAMETERS = {"epochs": 3, "batch_size": 16, "learning_rate": 2e-5, "max_length": 512}


def read(name: str) -> list[dict]:
    lines = (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def embed(texts: list[str]) -> np.ndarray:
    embedder = OllamaTextEmbedder(settings)
    batches = [embedder.embed(texts[i : i + 64]) for i in range(0, len(texts), 64)]
    return np.asarray([vector for batch in batches for vector in batch])


def dense_candidates(rows: list[dict], passages: list[dict], vectors: np.ndarray) -> list[list]:
    """Mêmes candidats pour les trois variantes : les premiers passages selon BGE-M3."""
    scores = embed([row["question"] for row in rows]) @ vectors.T
    return [[passages[i] for i in np.argsort(-line)[:CANDIDATES]] for line in scores]


def metrics(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    gains = [1.0 if item in relevant else 0.0 for item in ranked]
    ideal = sum(1 / np.log2(i + 2) for i in range(min(5, len(relevant))))
    first = next((i for i, gain in enumerate(gains[:10]) if gain), None)
    return {
        "ndcg_5": sum(g / np.log2(i + 2) for i, g in enumerate(gains[:5])) / ideal,
        "mrr_10": 0.0 if first is None else 1 / (first + 1),
        "recall_5": sum(gains[:5]) / min(5, len(relevant)),
        "top_1": gains[0],
    }


def evaluate(rows: list[dict], candidates: list[list], model: CrossEncoder | None) -> dict:
    """Moyennes et intervalles à 95 % ; le tirage se fait par fait, pas par reformulation."""
    if model is None:
        ranking = [[p["id"] for p in items] for items in candidates]
    else:
        pairs = [
            (r["question"], p["text"])
            for r, items in zip(rows, candidates, strict=True)
            for p in items
        ]
        scores = model.predict(pairs, batch_size=32, show_progress_bar=False).reshape(
            len(rows), CANDIDATES
        )
        ranking = [
            [items[i]["id"] for i in np.argsort(-line)]
            for items, line in zip(candidates, scores, strict=True)
        ]
    per_question = [
        metrics(ranked, set(row["relevant_ids"])) for ranked, row in zip(ranking, rows, strict=True)
    ]
    facts = {}
    for index, row in enumerate(rows):
        facts.setdefault(row["id"].rsplit(":", 1)[0], []).append(index)
    groups, rng = list(facts.values()), np.random.default_rng(SEED)
    result = {}
    for name in per_question[0]:
        values = np.asarray([item[name] for item in per_question])
        by_fact = np.asarray([values[group].mean() for group in groups])
        draws = by_fact[rng.integers(0, len(by_fact), (2000, len(by_fact)))].mean(axis=1)
        low, high = np.percentile(draws, [2.5, 97.5])
        result[name] = {
            "mean": round(float(values.mean()), 4),
            "ci95": [round(float(low), 4), round(float(high), 4)],
        }
    return result


def main() -> None:
    set_seed(SEED)
    started = time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    passages = read("passages")
    splits = {name: read(name) for name in ("train", "validation", "test")}
    vectors = embed([p["text"] for p in passages])
    candidates = {
        name: dense_candidates(splits[name], passages, vectors) for name in ("validation", "test")
    }

    results = {name: {"sans_reranker": evaluate(splits[name], candidates[name], None)}
               for name in candidates}  # fmt: skip
    model = CrossEncoder(
        settings.reranker_model, max_length=PARAMETERS["max_length"], device=device
    )
    for name, items in candidates.items():
        results[name]["origine"] = evaluate(splits[name], items, model)
    print(json.dumps(results["validation"], indent=1), flush=True)

    pairs = [
        (row["question"], row[key], label)
        for row in splits["train"]
        for key, label in (("positive", 1.0), ("negative", 0.0))
    ]
    dataset = Dataset.from_dict(
        {
            "question": [p[0] for p in pairs],
            "passage": [p[1] for p in pairs],
            "label": [p[2] for p in pairs],
        }
    )
    checkpoints = settings.root_dir / "artifacts" / "reranker"
    shutil.rmtree(checkpoints, ignore_errors=True)
    trainer = CrossEncoderTrainer(
        model=model,
        args=CrossEncoderTrainingArguments(
            output_dir=str(checkpoints),
            num_train_epochs=PARAMETERS["epochs"],
            per_device_train_batch_size=PARAMETERS["batch_size"],
            learning_rate=PARAMETERS["learning_rate"],
            warmup_steps=0.1,
            save_strategy="epoch",
            logging_steps=20,
            # Sans cela, le cache du GPU grossit jusqu'à saturer la mémoire du Mac.
            torch_empty_cache_steps=10,
            report_to=[],
            seed=SEED,
            dataloader_pin_memory=False,
        ),
        train_dataset=dataset,
        loss=BinaryCrossEntropyLoss(model),
    )
    trainer.train()
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]

    # L'époque est choisie sur la validation, comme la variante finale.
    epochs = []
    paths = sorted(checkpoints.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    for epoch, path in enumerate(paths, start=1):
        candidate = CrossEncoder(str(path), max_length=PARAMETERS["max_length"], device=device)
        scores = evaluate(splits["validation"], candidates["validation"], candidate)
        epochs.append((scores["ndcg_5"]["mean"], -epoch, epoch, candidate, scores))
        print(f"époque {epoch} : nDCG@5 validation {scores['ndcg_5']['mean']}", flush=True)
    _score, _order, best_epoch, best, validation_scores = max(epochs, key=lambda e: e[:2])
    results["validation"]["adapte"] = validation_scores
    results["test"]["adapte"] = evaluate(splits["test"], candidates["test"], best)
    best.save_pretrained(str(OUTPUT / "adapte"))

    # À égalité, la variante la plus simple l'emporte.
    order = ["sans_reranker", "origine", "adapte"]
    selected = max(
        order, key=lambda n: (results["validation"][n]["ndcg_5"]["mean"], -order.index(n))
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selection = {"variant": selected, "criterion": "nDCG@5 sur la validation"}
    (OUTPUT / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "base_model": settings.reranker_model,
        "embedding": settings.embed_model,
        "seed": SEED,
        "device": device,
        "parameters": PARAMETERS,
        "best_epoch": best_epoch,
        "candidates": CANDIDATES,
        "sizes": {name: len(rows) for name, rows in splits.items()},
        "passages": len(passages),
        "selected_on_validation": selected,
        "seconds": round(time.time() - started),
        "results": results,
        "data_status": splits["train"][0]["review"],
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{settings.root_dir}/mlflow.db")
    )
    mlflow.set_experiment("maintidoc-reranker")
    with mlflow.start_run(run_name="mmarco-minilm-adapte"):
        mlflow.log_params({**PARAMETERS, "base_model": settings.reranker_model, "seed": SEED,
                           "best_epoch": best_epoch, "selected": selected})  # fmt: skip
        for step, loss in enumerate(losses):
            mlflow.log_metric("train_loss", loss, step=step)
        for split, variants in results.items():
            for variant, scores in variants.items():
                for name, value in scores.items():
                    mlflow.log_metric(f"{split}_{variant}_{name}", value["mean"])
        mlflow.log_dict(report, "reranker.json")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
