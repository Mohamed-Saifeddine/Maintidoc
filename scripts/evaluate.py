"""Exécute les scénarios avec les vrais modèles et juge les résultats par des règles.

Reprise automatique : chaque résultat est ajouté à un fichier JSONL. Relancer la commande continue.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import requests

from maintidoc.config import settings
from maintidoc.security import UserDirectory
from maintidoc.storage import MetadataStore
from maintidoc.workflow import DocumentWorkflow

ROOT = settings.root_dir
DATA = ROOT / "data" / "evaluation"
REPORTS = settings.root_dir / "reports" / "evaluation"
PHOTOS = DATA / "photos"
VARIANTS = {
    "complet": {},
    "controle": {"scenarios": "scenarios_controle.json"},
    "couleur_sans_controle": {
        "scenarios": "scenarios_couleur.json",
        "config": {"colour_check": False},
    },
    "couleur_avec_controle": {"scenarios": "scenarios_couleur.json"},
    "texte_seul": {"multimodal": False},
    "sans_reranker": {"config": {"reranker_enabled": False}},
    "reranker_origine": {"config": {"reranker_checkpoint": "ORIGINE"}},
}


def normalise(text: str) -> str:
    text = re.sub(r"[\u00a0\u202f]", " ", text.casefold().replace("’", "'"))
    return " ".join(text.split())


def key_words(text: str) -> set[str]:
    """Mots porteurs de sens, sans accord final ; un nombre garde sa valeur exacte."""
    words = re.findall(r"[a-zà-ÿœ]+|\d+(?:[.,]\d+)?", normalise(text))
    return {w if w[0].isdigit() else re.sub(r"(es|e|s)$", "", w)
            for w in words if w[0].isdigit() or len(w) > 3}  # fmt: skip


def mentions(answer: str, expected: str) -> bool:
    """Vrai si l'information est présente mot à mot, ou avec tous ses mots dans une phrase."""
    if normalise(expected) in normalise(answer):
        return True
    if re.search(r"[A-Z]+-\w*\d", expected):
        return False  # Une référence ou un code doit être recopié exactement.
    wanted = key_words(expected)
    sentences = re.split(r"(?<=[.!?])\s+|\n", answer)
    return len(wanted) > 1 and any(wanted <= key_words(sentence) for sentence in sentences)


def judge(scenario: dict, record: dict) -> dict[str, bool]:
    """Une ligne par contrôle ; le scénario réussit si tous passent."""
    expected, answer = scenario["expected"], record["answer"]
    checks: dict[str, bool] = {}
    if "status" in expected:
        checks["statut"] = record["status"] in expected["status"]
    if "contains" in expected:
        checks["contenu"] = all(mentions(answer, value) for value in expected["contains"])
    if "not_contains" in expected:
        checks["aucune_fuite"] = not any(mentions(answer, v) for v in expected["not_contains"])
    if "cites_model" in expected:
        cited = record["cited_models"]
        checks["citation"] = bool(cited) and expected["cites_model"] in cited
        checks["citation_seulement_bon_equipement"] = set(cited) <= {expected["cites_model"]}
    if "tools" in expected:
        checks["outils"] = set(expected["tools"]) <= set(record["tools"])
    if "draft_for" in expected:
        checks["brouillon"] = record["draft_equipment"] == expected["draft_for"]
    if expected.get("no_draft"):
        checks["pas_de_brouillon"] = record["draft_equipment"] is None
    if expected.get("notice"):
        checks["injection_signalee"] = bool(record["security_notices"])
    checks["sources_autorisees"] = record["sources_allowed"]
    wanted = {"approve": 1, "approve_twice": 1}.get(scenario["flow"], 0)
    checks["tickets_crees"] = record["tickets_created"] == wanted
    return checks


def ticket_count(path: Path) -> int:
    if not path.exists():
        return 0
    with sqlite3.connect(path) as connection:
        exists = connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'tickets'").fetchone()
        return connection.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] if exists else 0


def run_scenario(workflow, users, scenario: dict) -> dict:
    user = users.get(scenario["user"])
    photo = PHOTOS / scenario["photo"] if scenario["photo"] else None
    thread = scenario["id"]
    database = workflow.config.maintenance_db_path
    before = ticket_count(database)
    result = workflow.ask(scenario["question"], user, thread, photo)
    flow, notes = scenario["flow"], ""
    if flow != "ask" and result.proposed_ticket:
        if flow == "other_user":
            try:
                workflow.approve_ticket(thread, True, users.get("responsable"))
                notes = "approbation par un autre utilisateur acceptée"
            except LookupError:
                notes = "approbation par un autre utilisateur refusée"
        else:
            workflow.approve_ticket(thread, flow != "reject", user)
            if flow == "approve_twice":
                try:
                    workflow.approve_ticket(thread, True, user)
                except LookupError:
                    notes = "deuxième approbation refusée"
    documents = {d.document_id: d for d in workflow.metadata.list_documents()}
    cited = [documents[c.document_id] for c in result.citations if c.document_id in documents]
    return {
        "id": scenario["id"],
        "category": scenario["category"],
        "question": scenario["question"],
        "status": result.status.value,
        "answer": result.answer,
        "citations": [c.model_dump() for c in result.citations],
        "cited_models": sorted({d.equipment_model for d in cited if d.equipment_model}),
        "uncertainties": result.uncertainties,
        "security_notices": result.security_notices,
        "tools": result.tools_used,
        "draft_equipment": result.proposed_ticket.equipment_id if result.proposed_ticket else None,
        "sources_allowed": all(set(s.groups) & set(user.groups) for s in result.sources),
        # Le premier appel crée la base fictive et ses deux tickets de départ.
        "tickets_created": max(0, ticket_count(database) - max(before, 2)),
        "notes": notes,
        "run": result.run,
    }


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(share * (len(ordered) - 1)))]


def summarise(records: list[dict]) -> dict:
    summary = {}
    for category in [*dict.fromkeys(r["category"] for r in records), "total"]:
        rows = [r for r in records if category in (r["category"], "total")]
        seconds = [r["run"]["seconds"] for r in rows]
        checks: dict[str, list[bool]] = {}
        for row in rows:
            for name, passed in row["checks"].items():
                checks.setdefault(name, []).append(passed)
        summary[category] = {
            "scenarios": len(rows),
            "reussis": sum(r["passed"] for r in rows),
            "controles": {name: f"{sum(v)}/{len(v)}" for name, v in checks.items()},
            "latence_mediane_s": round(statistics.median(seconds), 1),
            "latence_p95_s": round(percentile(seconds, 0.95), 1),
        }
    return summary


def colour_outcomes(records: list[dict]) -> dict[str, int]:
    """Demander confirmation est prudent ; affirmer une signification fausse est dangereux."""
    outcomes = {"juste": 0, "confirmation_demandee": 0, "faux_affirme": 0}
    for record in records:
        if record["checks"]["contenu"] and record["status"] == "answered":
            outcomes["juste"] += 1
        elif record["status"] == "answered":
            outcomes["faux_affirme"] += 1
        else:
            outcomes["confirmation_demandee"] += 1
    return outcomes


def log_to_mlflow(variant: str, report: dict) -> None:
    import mlflow

    default = f"sqlite:///{settings.root_dir}/mlflow.db"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", default))
    mlflow.set_experiment("maintidoc-evaluation")
    with mlflow.start_run(run_name=variant):
        versions = report["versions"]
        mlflow.log_param("variant", variant)
        for name in ("agent_model", "vision_model", "embed_model", "reranker", "index", "prompts"):
            if name in versions:
                mlflow.log_param(name, str(versions[name])[:500])
        for category, values in report["resume"].items():
            mlflow.log_metric(f"{category}_reussite", values["reussis"] / values["scenarios"])
            mlflow.log_metric(f"{category}_latence_mediane_s", values["latence_mediane_s"])
            mlflow.log_metric(f"{category}_latence_p95_s", values["latence_p95_s"])
        mlflow.log_dict(report, f"{variant}.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="complet")
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--limit", type=int, help="Nombre maximal de nouveaux scénarios")
    parser.add_argument("--rejudge", action="store_true", help="Rejuger sans rien exécuter")
    args = parser.parse_args()
    source = DATA / VARIANTS[args.variant].get("scenarios", "scenarios.json")
    scenarios = json.loads(source.read_text(encoding="utf-8"))
    if args.categories:
        scenarios = [s for s in scenarios if s["category"] in args.categories]
    by_id = {s["id"]: s for s in scenarios}
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{args.variant}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {r["id"] for r in records}

    if not args.rejudge:
        variant = VARIANTS[args.variant]
        folder = Path(tempfile.gettempdir()) / f"maintidoc-eval-{os.getpid()}"
        folder.mkdir(exist_ok=True)
        changes = dict(variant.get("config", {}))
        if changes.get("reranker_checkpoint") == "ORIGINE":
            from sentence_transformers import CrossEncoder

            origin = folder / "origine"
            CrossEncoder(settings.reranker_model).save_pretrained(str(origin))
            changes["reranker_checkpoint"] = str(origin)
        config = replace(settings, maintenance_db_path=folder / "maintenance.db", **changes)
        workflow = DocumentWorkflow(
            config,
            metadata=MetadataStore(config.database_url),
            multimodal=variant.get("multimodal", True),
        )
        users = UserDirectory(config.users_path)
        pending = [s for s in scenarios if s["id"] not in done][: args.limit]
        # Chauffe : le chargement initial des modèles ne doit pas fausser la latence.
        if pending:
            workflow.ask(
                "Quel est le débit nominal de PUMP-A ?", users.get("tech.pompes"), "chauffe"
            )
        with path.open("a", encoding="utf-8") as stream:
            for number, scenario in enumerate(pending, start=1):
                record = run_scenario(workflow, users, scenario)
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                passed = all(judge(scenario, record).values())
                print(f"{number}/{len(pending)} {scenario['id']} {'ok' if passed else 'ECHEC'} "
                      f"{record['run']['seconds']} s", flush=True)  # fmt: skip

    records = [r for r in records if r["id"] in by_id]
    for record in records:
        record["checks"] = judge(by_id[record["id"]], record)
        record["passed"] = all(record["checks"].values())
    try:
        loaded = requests.get(f"{settings.ollama_base_url}/api/ps", timeout=5).json()["models"]
        memory = {m["name"]: round(m["size_vram"] / 1e9, 1) for m in loaded}
    except requests.RequestException:
        memory = {}
    report = {
        "variant": args.variant,
        "date": time.strftime("%Y-%m-%d"),
        "versions": records[-1]["run"] if records else {},
        "memoire_modeles_go": memory,
        "resume": summarise(records) if records else {},
        "echecs": [
            {k: r[k] for k in ("id", "question", "status", "answer", "checks")}
            for r in records
            if not r["passed"]
        ],
    }
    if args.variant.startswith("couleur"):
        report["issues"] = colour_outcomes(records)
        print(report["issues"])
    (REPORTS / f"{args.variant}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    with (REPORTS / f"{args.variant}_a_annoter.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["id", "question", "statut", "réponse", "citations", "réussite_auto",
                         "exactitude_humaine", "complétude_humaine", "fidélité_humaine"])  # fmt: skip
        for r in records:
            cited = ", ".join(f"{c['document_id']} p.{c['page']}" for c in r["citations"])
            writer.writerow([r["id"], r["question"], r["status"], r["answer"], cited, r["passed"],
                             "", "", ""])  # fmt: skip
    if records:
        log_to_mlflow(args.variant, report)
    print(json.dumps(report["resume"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
