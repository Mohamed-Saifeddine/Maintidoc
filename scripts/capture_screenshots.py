"""Captures d'écran réelles de l'application en marche, pour le README.

L'API, l'interface et MLflow doivent tourner. Lancement :
uv run --with playwright python scripts/capture_screenshots.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from create_users import DEMO_ACCOUNTS
from playwright.sync_api import Browser, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT / "data" / "evaluation" / "photos"
OUTPUT = ROOT / "docs" / "screenshots"
PASSWORDS = {account[0]: account[4] for account in DEMO_ACCOUNTS}
UI_URL = os.getenv("UI_URL", "http://localhost:8501")
MLFLOW_URL = os.getenv("MLFLOW_URL", "http://localhost:5002")


def shoot(page: Page, name: str) -> None:
    page.wait_for_timeout(1200)
    page.screenshot(path=OUTPUT / f"{name}.png")
    print(name, flush=True)


def open_app(browser: Browser, username: str | None = None, height: int = 900) -> Page:
    page = browser.new_page(viewport={"width": 1280, "height": height}, device_scale_factor=2)
    page.goto(UI_URL)
    page.get_by_label("Utilisateur").wait_for(timeout=60_000)
    if username:
        page.get_by_label("Utilisateur").fill(username)
        page.get_by_role("textbox", name="Mot de passe").fill(PASSWORDS[username])
        page.get_by_role("button", name="Se connecter").click()
        page.get_by_role("tab", name="Interroger").wait_for(timeout=30_000)
    return page


def ask(page: Page, question: str, photo: str | None = None) -> None:
    if photo:
        page.locator("input[type=file]").first.set_input_files(PHOTOS / photo)
        page.get_by_text(photo).first.wait_for()
        page.wait_for_timeout(3000)  # Laisse l'envoi se terminer avant de poser la question.
    box = page.get_by_test_id("stChatInputTextArea")
    box.fill(question)
    box.press("Enter")
    page.get_by_text("appels au modèle").last.wait_for(timeout=170_000)
    page.mouse.move(700, 300)
    page.mouse.wheel(0, -20_000)


def login(browser: Browser) -> None:
    shoot(open_app(browser, height=640), "connexion")


def indexation(browser: Browser) -> None:
    page = open_app(browser, "responsable", height=800)
    page.get_by_role("tab", name="Indexation").click()
    page.get_by_role("button", name="Indexer le corpus de démonstration").click()
    page.get_by_role("progressbar").first.wait_for(timeout=60_000)
    page.wait_for_timeout(6000)
    page.get_by_text("documents indexés").first.wait_for(timeout=600_000)
    shoot(page, "indexation")


def documents(browser: Browser) -> None:
    page = open_app(browser, "tech.pompes", height=800)
    page.get_by_role("tab", name="Documents").click()
    page.get_by_text("documents accessibles").wait_for()
    shoot(page, "documents")


def answer(browser: Browser) -> None:
    page = open_app(browser, "tech.pompes", height=1000)
    ask(page, "Que signifie le voyant orange fixe de PUMP-A et que faut-il faire ?")
    page.get_by_text("Éléments récupérés").click()
    shoot(page, "reponse_sourcee")


def photo(browser: Browser) -> None:
    page = open_app(browser, "tech.pompes", height=1150)
    ask(
        page,
        "Voici le panneau de commande. Que signifie ce voyant allumé en continu ?",
        "pump_a_orange.png",
    )
    shoot(page, "question_photo")


def ticket(browser: Browser) -> None:
    page = open_app(browser, "tech.pompes", height=1400)
    ask(page, "Prépare un ticket pour le voyant orange fixe de PUMP-A-001.")
    approve = page.get_by_role("button", name="Approuver et créer")
    approve.scroll_into_view_if_needed()
    shoot(page, "ticket_brouillon")
    approve.click()
    created = page.get_by_text("Ticket créé").first
    created.wait_for(timeout=60_000)
    created.scroll_into_view_if_needed()
    shoot(page, "ticket_cree")


def clarification(browser: Browser) -> None:
    page = open_app(browser, "tech.pompes")
    ask(page, "Que signifie ce voyant ?", "illisible.png")
    shoot(page, "clarification")


def access(browser: Browser) -> None:
    page = open_app(browser, "tech.pompes", height=640)
    ask(page, "Que signifie l'alarme E-10 sur CONVEYOR-B ?")
    shoot(page, "acces_refuse")


def injection(browser: Browser) -> None:
    page = open_app(browser, "tech.pompes")
    ask(page, "Résume le bulletin de service PUMP-D.")
    shoot(page, "injection")


def audit(browser: Browser) -> None:
    page = open_app(browser, "responsable", height=700)
    page.get_by_role("tab", name="Journal d'accès").click()
    page.get_by_text("Derniers accès").wait_for()
    shoot(page, "journal")


def mlflow(browser: Browser) -> None:
    page = browser.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=2)
    api = f"{MLFLOW_URL}/api/2.0/mlflow"
    experiment = page.request.get(
        f"{api}/experiments/get-by-name?experiment_name=maintidoc-reranker"
    ).json()["experiment"]["experiment_id"]
    run = page.request.post(f"{api}/runs/search", data={"experiment_ids": [experiment]}).json()
    run_id = run["runs"][0]["info"]["run_id"]
    page.goto(f"{MLFLOW_URL}/#/experiments/{experiment}/runs/{run_id}/model-metrics")
    page.get_by_text("test_adapte_ndcg_5").first.wait_for(timeout=30_000)
    # Panneau d'aide de MLflow, sans rapport avec le projet.
    if page.get_by_text("MLflow Assistant").count():
        page.mouse.click(1364, 36)
    page.wait_for_timeout(3000)
    shoot(page, "mlflow")


STEPS = {f.__name__: f for f in (login, indexation, documents, answer, photo, ticket,
                                 clarification, access, injection, audit, mlflow)}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", nargs="*", help=f"Parmi : {', '.join(STEPS)}")
    names = parser.parse_args().steps or list(STEPS)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        for name in names:
            STEPS[name](browser)
        browser.close()


if __name__ == "__main__":
    main()
