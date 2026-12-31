from concurrent.futures import Future

import httpx
from streamlit.testing.v1 import AppTest

from maintidoc.config import ROOT_DIR
from maintidoc.models import AgentAnswer, WorkflowStatus


def test_answer_survives_a_page_refresh(monkeypatch) -> None:
    """L'état garde la demande en cours : un nouveau passage du script affiche la réponse."""
    answer = AgentAnswer(
        answer="Température moteur élevée.",
        status=WorkflowStatus.ANSWERED,
        run={"seconds": 1, "model_calls": 1, "mcp_calls": 0, "index": "x", "reranker": "aucun"},
    )
    monkeypatch.setattr(httpx, "request", lambda *_args, **_options: httpx.Response(200, json=[]))
    future: Future = Future()
    future.set_result(httpx.Response(200, json=answer.model_dump(mode="json")))
    app = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=15)
    app.session_state["token"] = "jeton"
    app.session_state["user"] = {"display_name": "P", "groups": [], "role": "technicien"}
    app.session_state["messages"], app.session_state["thread"] = [], "fil"
    app.session_state["asking"] = {"question": "Voyant ?", "photo": None, "future": future}
    app.run()
    assert not app.exception
    assert any("Température moteur élevée." in item.value for item in app.markdown)
    assert app.session_state["asking"] is None


def test_login_page_is_shown_without_session() -> None:
    app = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=15).run()
    assert not app.exception
    assert [field.label for field in app.text_input] == ["Utilisateur", "Mot de passe"]
