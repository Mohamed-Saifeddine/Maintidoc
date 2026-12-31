"""Interface Streamlit. Elle ne parle qu'à l'API : aucun accès direct aux données."""

from __future__ import annotations

import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from uuid import uuid4

import httpx
import streamlit as st

API_URL = os.getenv("MAINTIDOC_API_URL", "http://localhost:8000")
GROUP_LABELS = {
    "equipe-pompes": "Équipe pompes",
    "equipe-convoyeurs": "Équipe convoyeurs",
    "responsables": "Responsables",
}
STATUS_LABELS = {
    "answered": ("success", "Réponse établie par les sources"),
    "needs_clarification": ("warning", "Précision nécessaire"),
    "insufficient_evidence": ("warning", "Preuves insuffisantes"),
    "awaiting_approval": ("info", "Ticket en attente de votre approbation"),
    "ticket_created": ("success", "Ticket créé"),
    "ticket_rejected": ("info", "Ticket refusé"),
    "refused": ("error", "Demande refusée"),
}

st.set_page_config(page_title="MAINTiDOC", page_icon="🔧", layout="wide")
state = st.session_state


@st.cache_resource
def executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=8)


def send(method: str, path: str, token: str | None, **options) -> httpx.Response:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return httpx.request(method, f"{API_URL}{path}", headers=headers, timeout=180, **options)


def api(method: str, path: str, **options) -> httpx.Response | None:
    return checked(lambda: send(method, path, state.get("token"), **options))


def checked(call) -> httpx.Response | None:
    """Affiche l'erreur éventuelle de l'API au lieu de laisser tomber la page."""
    try:
        response = call()
    except httpx.HTTPError:
        st.error(f"API injoignable à l'adresse {API_URL}. Lancez-la puis réessayez.")
        return None
    if response.status_code == 401 and state.get("token"):
        state.clear()
        state.notice = "Votre session a expiré. Reconnectez-vous."
        st.rerun()
    if response.is_error:
        detail = response.json().get("detail", "Erreur inconnue.")
        st.error(detail if isinstance(detail, str) else "Demande invalide.")
        return None
    return response


def login_page() -> None:
    _left, center, _right = st.columns([1, 1.2, 1])
    with center:
        st.title("🔧 MAINTiDOC")
        st.caption("Assistant documentaire de maintenance")
        if notice := state.pop("notice", None):
            st.info(notice)
        with st.form("connexion"):
            username = st.text_input("Utilisateur")
            password = st.text_input("Mot de passe", type="password")
            if st.form_submit_button("Se connecter", type="primary", width="stretch"):
                response = api("POST", "/login", json={"username": username, "password": password})
                if response:
                    data = response.json()
                    state.token, state.user = data["access_token"], data["user"]
                    state.messages, state.thread = [], str(uuid4())
                    st.rerun()
        st.caption("Comptes et équipements fictifs. Aide documentaire, sans diagnostic garanti.")


def show_answer(result: dict, key: str) -> None:
    kind, label = STATUS_LABELS[result["status"]]
    getattr(st, kind)(label)
    st.markdown(result["answer"])
    for notice in result["security_notices"]:
        st.error(f"🛡️ {notice}")
    if result["clarification_question"]:
        st.warning(result["clarification_question"])
    titles = {(s["document_id"], s["element_id"]): s for s in result["sources"]}
    if result["citations"]:
        st.markdown("**Sources citées**")
        for number, citation in enumerate(result["citations"]):
            source = titles.get((citation["document_id"], citation["element_id"]), {})
            text_column, button_column = st.columns([5, 1])
            text_column.markdown(
                f"- {source.get('title', citation['document_id'])}, page {citation['page']} "
                f"(`{citation['element_id']}`)"
            )
            open_document(button_column, citation["document_id"], f"{key}-{number}")
    if result["uncertainties"]:
        with st.expander("Incertitudes signalées", expanded=True):
            for item in result["uncertainties"]:
                st.write(f"- {item}")
    if result["visual_observation"]:
        with st.expander("Observation de la photo"):
            st.write(result["visual_observation"])
            st.caption("Une observation visuelle ne confirme pas un diagnostic.")
    if result["maintenance_history"] or result["open_tickets"]:
        with st.expander("Historique et tickets ouverts (service MCP)"):
            for event in result["maintenance_history"]:
                st.markdown(f"- **{event['occurred_at'][:10]}** : {event['summary']}")
            for ticket in result["open_tickets"]:
                st.markdown(f"- Ticket ouvert **{ticket['ticket_id']}** : {ticket['title']}")
    if result["sources"]:
        with st.expander(f"Éléments récupérés ({len(result['sources'])})"):
            for source in result["sources"]:
                st.markdown(f"**{source['title']}**, page {source['page']}")
                if source["image_path"]:
                    image = api("GET", f"/images/{source['document_id']}/{source['element_id']}")
                    if image:
                        st.image(image.content, width=360)
                else:
                    st.text(source["content"][:500])
    run = result["run"]
    st.caption(
        f"{run['seconds']} s · {run['model_calls']} appels au modèle · {run['mcp_calls']} appels "
        f"MCP · index {run['index']} · reranker {run['reranker']}"
    )


def open_document(container, document_id: str, key: str) -> None:
    if container.button("Ouvrir", key=f"open-{key}"):
        response = api("GET", f"/documents/{document_id}/file")
        if response:
            container.download_button(
                "Télécharger", response.content, f"{document_id}.pdf", key=f"get-{key}"
            )


def chat_tab() -> None:
    for number, message in enumerate(state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                if message["photo"]:
                    st.image(message["photo"], width=320)
                st.markdown(message["content"])
            else:
                show_answer(message["result"], str(number))

    if asking := state.get("asking"):
        show_progress(asking)
        return

    if ticket := state.get("pending"):
        with st.container(border=True):
            st.subheader("Validation humaine requise")
            st.write("Le ticket n'est pas encore créé. Vérifiez son contenu exact.")
            st.text_input("Équipement", ticket["equipment_id"], disabled=True)
            st.text_input("Titre", ticket["title"], disabled=True)
            st.text_area("Description", ticket["description"], height=200, disabled=True)
            approve, reject = st.columns(2)
            decision = None
            if approve.button("Approuver et créer", type="primary", width="stretch"):
                decision = True
            if reject.button("Refuser", width="stretch"):
                decision = False
            if decision is not None:
                response = api(
                    "POST", f"/tickets/{state.thread}/decision", json={"approved": decision}
                )
                if response:
                    state.messages.append({"role": "assistant", "result": response.json()})
                    state.pending = None
                    st.rerun()
        return

    resume_request()
    photo = st.file_uploader(
        "Photo pour la prochaine question (facultatif)",
        type=["png", "jpg", "jpeg", "webp"],
        key=f"photo-{len(state.messages)}",
    )
    question = st.chat_input("Exemple : que signifie le voyant orange fixe de PUMP-A ?")
    if not question:
        return
    content = photo.getvalue() if photo else None
    # Calcul en arrière-plan : un rafraîchissement de la page ne peut pas perdre la réponse.
    state.asking = {
        "question": question,
        "photo": content,
        "future": executor().submit(
            send,
            "POST",
            "/ask",
            state.token,
            data={"question": question, "thread_id": state.thread},
            files={"photo": ("photo", content)} if content else None,
        ),
    }
    st.rerun()


@st.fragment(run_every=2)
def resume_request() -> None:
    """Rattrape une demande lancée pendant un rafraîchissement, par exemple un envoi de photo."""
    if state.get("asking"):
        st.rerun()


def show_progress(asking: dict) -> None:
    with st.chat_message("user"):
        if asking["photo"]:
            st.image(asking["photo"], width=320)
        st.markdown(asking["question"])
    future: Future = asking["future"]
    with st.spinner("Recherche des sources et préparation de la réponse…"):
        while not future.done():
            time.sleep(0.3)
    response = checked(future.result)
    state.asking = None
    if response:
        result = response.json()
        state.messages.append(
            {"role": "user", "content": asking["question"], "photo": asking["photo"]}
        )
        state.messages.append({"role": "assistant", "result": result})
        state.pending = result["proposed_ticket"]
        st.rerun()


def documents_tab() -> None:
    response = api("GET", "/documents")
    if not response:
        return
    documents = response.json()
    st.write(f"{len(documents)} documents accessibles à votre compte.")
    st.dataframe(
        [
            {
                "Titre": d["title"],
                "Version": d["version"],
                "Équipement": d["equipment_model"] or d["equipment_type"],
                "Pages": d["pages"],
                "Groupes": ", ".join(GROUP_LABELS[g] for g in d["groups"]),
            }
            for d in documents
        ],
        width="stretch",
        hide_index=True,
    )
    st.markdown("**Ouvrir un document par son identifiant**")
    identifier = st.text_input("Identifiant", placeholder="manuel_pump_a")
    if identifier:
        open_document(st, identifier.strip(), "direct")


def index_tab() -> None:
    status = api("GET", "/index/status")
    if not status:
        return
    status = status.json()
    texts, images = st.columns(2)
    texts.metric("Passages et tableaux indexés", status["counts"]["text_and_tables"])
    images.metric("Images et figures indexées", status["counts"]["images"])
    if status["running"]:
        st.progress(status["progress"], text=status["message"])
        time.sleep(2)
        st.rerun()
    if status["message"]:
        st.info(status["message"])
    if st.button("Indexer le corpus de démonstration", type="primary") and api(
        "POST", "/index/corpus"
    ):
        st.rerun()
    with st.form("document"):
        st.markdown("**Ajouter un document PDF**")
        pdf = st.file_uploader("PDF", type=["pdf"])
        title = st.text_input("Titre")
        equipment_type = st.selectbox("Type d'équipement", ["pompe", "convoyeur", "general"])
        groups = st.multiselect(
            "Groupes autorisés", list(GROUP_LABELS), ["responsables"], GROUP_LABELS.get
        )
        if st.form_submit_button("Indexer ce document") and pdf:
            sent = api(
                "POST",
                "/index/document",
                files={"pdf": (pdf.name, pdf.getvalue(), "application/pdf")},
                data={"title": title, "equipment_type": equipment_type, "groups": groups},
            )
            if sent:
                st.rerun()


def audit_tab() -> None:
    response = api("GET", "/audit")
    if response:
        st.write("Derniers accès. Aucune question ni réponse n'est journalisée.")
        st.dataframe(
            [
                {
                    "Date": e["at"][:19].replace("T", " "),
                    "Utilisateur": e["username"],
                    "Action": e["action"],
                    "Cible": e["target"],
                    "Résultat": "autorisé" if e["allowed"] else "refusé",
                }
                for e in response.json()
            ],
            width="stretch",
            hide_index=True,
        )


if not state.get("token"):
    login_page()
    st.stop()

with st.sidebar:
    st.title("🔧 MAINTiDOC")
    st.write(state.user["display_name"])
    st.caption("Accès : " + ", ".join(GROUP_LABELS[g] for g in state.user["groups"]))
    if st.button("Nouvelle conversation", width="stretch"):
        state.messages, state.thread, state.pending = [], str(uuid4()), None
        state.asking = None
        st.rerun()
    if st.button("Se déconnecter", width="stretch"):
        state.clear()
        st.rerun()
    st.divider()
    st.caption(
        "Aide documentaire : ne pilote aucun équipement et ne remplace ni les procédures de "
        "sécurité ni un technicien habilité."
    )

names = ["Interroger", "Documents"]
is_manager = state.user["role"] == "responsable"
if is_manager:
    names += ["Indexation", "Journal d'accès"]
tabs = st.tabs(names)
with tabs[0]:
    chat_tab()
with tabs[1]:
    documents_tab()
if is_manager:
    with tabs[2]:
        index_tab()
    with tabs[3]:
        audit_tab()
