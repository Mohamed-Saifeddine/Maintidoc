from __future__ import annotations

import hashlib
import sys
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import streamlit as st
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from maintidoc.config import settings
from maintidoc.health import ollama_health
from maintidoc.indexing import DocumentIndexer
from maintidoc.vector_store import QdrantVectorStore
from maintidoc.workflow import DocumentWorkflow

st.set_page_config(page_title="MAINTiDOC", page_icon="📚", layout="wide")
settings.ensure_directories()


@st.cache_resource
def get_indexer() -> DocumentIndexer:
    return DocumentIndexer(settings)


@st.cache_resource
def get_workflow() -> DocumentWorkflow:
    return DocumentWorkflow(settings)


def save_upload(uploaded_file) -> Path:
    data = uploaded_file.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:12]
    safe_name = Path(uploaded_file.name).name.replace(" ", "_")
    destination = settings.uploads_dir / f"{digest}_{safe_name}"
    destination.write_bytes(data)
    return destination


def save_chat_image(uploaded_file) -> Path:
    data = uploaded_file.getvalue()
    if len(data) > 10 * 1024 * 1024:
        raise ValueError("L'image dépasse la limite de 10 Mo.")
    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > 20_000_000:
                raise ValueError("L'image dépasse la limite de 20 mégapixels.")
            normalized = image.convert("RGB")
            digest = hashlib.sha256(data).hexdigest()[:12]
            safe_stem = Path(uploaded_file.name).stem.replace(" ", "_")
            destination = settings.uploads_dir / f"{digest}_{safe_stem}.png"
            normalized.save(destination, format="PNG", optimize=True)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Le fichier envoyé n'est pas une image valide.") from exc
    return destination


def run_indexing(pdf_path: Path) -> None:
    progress_bar = st.progress(0.0)
    status = st.empty()

    def update(message: str, value: float) -> None:
        progress_bar.progress(value)
        status.info(message)

    try:
        stats = get_indexer().index(pdf_path, update)
    except Exception as exc:
        status.error(f"Échec de l'indexation : {exc}")
        st.exception(exc)
        return
    status.success("Document indexé avec succès.")
    st.session_state["last_stats"] = stats.model_dump()
    st.session_state.pop("pending_ticket", None)
    get_workflow.clear()


st.title("📚 MAINTiDOC")
st.caption("RAG multimodal agentique — texte, tableaux et images")

with st.sidebar:
    st.header("État du système")
    ollama_ok, installed_models = ollama_health(settings)
    st.write("Ollama", "✅" if ollama_ok else "❌")
    required = [settings.embed_model, settings.vision_model, settings.agent_model]
    for model in required:
        installed = model in installed_models or model.split(":")[0] in {
            item.split(":")[0] for item in installed_models
        }
        st.write(f"{'✅' if installed else '⚠️'} `{model}`")
    try:
        counts = QdrantVectorStore(settings).counts()
        st.write(f"Textes/tableaux : **{counts['text_and_tables']}**")
        st.write(f"Images : **{counts['images']}**")
    except Exception as exc:
        st.warning(f"Qdrant indisponible : {exc}")

    st.divider()
    st.caption(f"Embeddings : {settings.embed_model}")
    st.caption(f"Vision : {settings.vision_model}")
    st.caption(f"Agent : {settings.agent_model}")

index_tab, chat_tab, architecture_tab = st.tabs(["1. Indexer", "2. Interroger", "Architecture"])

with index_tab:
    st.subheader("Choisir et indexer un PDF")
    uploaded = st.file_uploader("Importer un document PDF", type=["pdf"])
    col1, col2 = st.columns(2)
    with col1:
        if uploaded and st.button(
            "Indexer le PDF importé", type="primary", use_container_width=True
        ):
            run_indexing(save_upload(uploaded))
    with col2:
        if st.button("Indexer le rapport UNICEF fourni", use_container_width=True):
            if settings.default_pdf.exists():
                run_indexing(settings.default_pdf)
            else:
                st.error(f"Document absent : {settings.default_pdf}")

    if "last_stats" in st.session_state:
        stats = st.session_state["last_stats"]
        st.success(
            f"{stats['pages']} pages — {stats['text_chunks']} passages — "
            f"{stats['tables']} tableaux — {stats['images']} images"
        )

with chat_tab:
    st.subheader("Poser une question")
    st.info(
        "L'agent choisit lui-même entre la recherche textuelle, visuelle ou multimodale. "
        "Les réponses doivent citer la page et l'élément utilisés."
    )
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "workflow_thread_id" not in st.session_state:
        st.session_state.workflow_thread_id = str(uuid4())
    if "chat_image_key" not in st.session_state:
        st.session_state.chat_image_key = 0
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if (image_path := message.get("image_path")) and Path(image_path).exists():
                st.image(image_path, width=360)
            st.markdown(message["content"])

    chat_image = st.file_uploader(
        "Ajouter une image à la prochaine question (facultatif)",
        type=["png", "jpg", "jpeg", "webp"],
        key=f"chat_image_{st.session_state.chat_image_key}",
        disabled="pending_ticket" in st.session_state,
        help="10 Mo maximum. La photo sera analysée localement avec Qwen2.5-VL.",
    )
    if chat_image:
        st.image(chat_image, caption="Image jointe à la prochaine question", width=360)

    question = st.chat_input(
        "Ex. Quelles sont les principales dépenses du programme ?",
        disabled="pending_ticket" in st.session_state,
    )
    if question:
        try:
            user_image_path = save_chat_image(chat_image) if chat_image else None
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        st.session_state.chat_image_key += 1
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
                "image_path": str(user_image_path) if user_image_path else None,
            }
        )
        with st.chat_message("user"):
            if user_image_path:
                st.image(user_image_path, width=360)
            st.markdown(question)
        with st.chat_message("assistant"):
            progress_status = st.status(
                "L'agent recherche les sources puis prépare la réponse…",
                expanded=True,
            )
            try:
                result = get_workflow().ask(
                    question,
                    progress=progress_status.write,
                    thread_id=st.session_state.workflow_thread_id,
                    image_path=user_image_path,
                )
                progress_status.update(
                    label="Réponse terminée",
                    state="complete",
                    expanded=False,
                )
                st.markdown(result.answer)
                status_col, route_col = st.columns(2)
                status_col.caption(f"Statut : `{result.status.value}`")
                if result.route:
                    route_col.caption(f"Route : `{result.route.value}`")
                if result.user_image_path and not result.visual_observation:
                    st.warning("La photo jointe n'a pas pu être analysée : réponse sans elle.")
                if result.uncertainties:
                    with st.expander("Incertitudes signalées", expanded=True):
                        for uncertainty in result.uncertainties:
                            st.write(f"- {uncertainty}")
                if result.clarification_question:
                    st.warning(result.clarification_question)
                if result.tools_used:
                    st.caption("Outils utilisés : " + ", ".join(result.tools_used))
                if result.visual_observation:
                    with st.expander("Observation de la photo par Qwen2.5-VL"):
                        st.write(result.visual_observation)
                        st.caption(
                            "Cette observation visuelle ne constitue pas un diagnostic confirmé."
                        )
                if result.maintenance_history:
                    with st.expander(
                        f"Historique MCP ({len(result.maintenance_history)} interventions)"
                    ):
                        for event in result.maintenance_history:
                            st.markdown(
                                f"**{event['occurred_at']}** — {event['summary']} "
                                f"(`{event['technician']}`)"
                            )
                if result.open_tickets:
                    with st.expander(f"Tickets ouverts MCP ({len(result.open_tickets)})"):
                        for ticket in result.open_tickets:
                            st.markdown(f"**{ticket['ticket_id']} — {ticket['title']}**")
                            st.write(ticket["description"])
                if result.sources:
                    with st.expander(f"Sources récupérées ({len(result.sources)})"):
                        for source in result.sources:
                            st.markdown(f"**{source.citation}** — score {source.score:.3f}")
                            st.write(source.content[:700])
                            if source.image_path and Path(source.image_path).exists():
                                st.image(source.image_path, width=320)
                st.session_state.messages.append({"role": "assistant", "content": result.answer})
                if result.proposed_ticket:
                    st.session_state["pending_ticket"] = result.proposed_ticket.model_dump()
            except Exception as exc:
                progress_status.update(
                    label="La génération a échoué",
                    state="error",
                    expanded=True,
                )
                st.error(f"Impossible de répondre : {exc}")
                st.exception(exc)

    if pending_ticket := st.session_state.get("pending_ticket"):
        st.divider()
        st.subheader("Validation humaine requise")
        st.warning("Le ticket n'a pas encore été créé. Vérifiez son contenu exact.")
        st.text_input("Équipement", value=pending_ticket["equipment_id"], disabled=True)
        st.text_input("Titre", value=pending_ticket["title"], disabled=True)
        st.text_area(
            "Description",
            value=pending_ticket["description"],
            height=180,
            disabled=True,
        )
        approve_col, reject_col = st.columns(2)
        if approve_col.button("Approuver et créer", type="primary", use_container_width=True):
            with st.spinner("Création du ticket via MCP…"):
                resumed = get_workflow().approve_ticket(
                    st.session_state.workflow_thread_id, approved=True
                )
            st.session_state.messages.append({"role": "assistant", "content": resumed.answer})
            st.session_state.pop("pending_ticket", None)
            st.rerun()
        if reject_col.button("Refuser", use_container_width=True):
            resumed = get_workflow().approve_ticket(
                st.session_state.workflow_thread_id, approved=False
            )
            st.session_state.messages.append({"role": "assistant", "content": resumed.answer})
            st.session_state.pop("pending_ticket", None)
            st.rerun()

with architecture_tab:
    st.subheader("Pipeline exécuté")
    st.code(
        """Question + photo utilisateur → Qwen2.5-VL
                    ↓
PDF
 ├─ LlamaIndex + PyMuPDF → passages textuels
 ├─ pdfplumber → tableaux Markdown
 └─ PyMuPDF → images originales
       ├─ BGE-M3/Ollama → vecteurs texte et tableaux (1024)
       └─ CLIP → vecteurs images (512)
                    ↓
            Qdrant (2 collections)
                    ↓
     Superviseur LangGraph + Qwen/Ollama
       ├─ agent recherche texte/tableaux
       ├─ agent recherche images
       ├─ agent recherche multimodale
       ├─ vérificateur de preuves
       ├─ historique et tickets via MCP
       ├─ préparation du brouillon
       └─ interruption pour validation humaine
                    ↓
       réponse / clarification / ticket approuvé""",
        language="text",
    )
