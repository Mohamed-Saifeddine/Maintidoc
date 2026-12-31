from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from maintidoc.approval import issue_approval_token, ticket_idempotency_key
from maintidoc.config import Settings
from maintidoc.lamp import check_colour, named_colours
from maintidoc.llm import CURRENT_BUDGET, Budget, BudgetExceeded, ModelGateway
from maintidoc.mcp_client import MaintenanceMCPClient, MCPAccessDenied, MCPToolError
from maintidoc.models import (
    AgentAnswer,
    Citation,
    ElementType,
    EvidenceVerdict,
    GeneratedResponse,
    RequestPlan,
    RetrievalRoute,
    SearchHit,
    TicketDraft,
    WorkflowStatus,
)
from maintidoc.prompts import load_prompts
from maintidoc.reranker import reranker_version
from maintidoc.retrieval import MultimodalRetriever
from maintidoc.security import User, issue_session_token, neutralise_instructions
from maintidoc.storage import MetadataStore, file_store

MISSING_CITATION = (
    "La réponse ne cite aucune des sources documentaires récupérées : vérifiez-la avant usage."
)
INJECTION_NOTICE = "Une instruction cachée a été ignorée dans : {place}."


class WorkflowState(TypedDict, total=False):
    user: User
    question: str
    route: RetrievalRoute
    route_reason: str
    needs_history: bool
    wants_ticket: bool
    beyond_role: bool
    equipment_id: str | None
    sources: list[SearchHit]
    evidence_sufficient: bool
    evidence_reason: str
    status: WorkflowStatus
    answer: str
    citations: list[Citation]
    uncertainties: list[str]
    security_notices: list[str]
    clarification_question: str | None
    tools_used: list[str]
    maintenance_history: list[dict[str, Any]]
    open_tickets: list[dict[str, Any]]
    proposed_ticket: dict[str, Any] | None
    approval_token: str
    idempotency_key: str
    created_ticket: dict[str, Any] | None
    maintenance_failed: bool
    equipment_unknown: bool
    access_denied: bool
    mcp_call_count: int
    user_image_path: str | None
    visual_observation: str | None
    lamp_colour: str | None
    colour_problem: str | None


def fallback_route(question: str) -> RetrievalRoute:
    normalized = question.casefold()
    visual_terms = {"image", "photo", "figure", "carte", "graphique", "visuel", "schéma", "montre"}
    text_terms = {
        "texte",
        "tableau",
        "montant",
        "budget",
        "dépense",
        "combien",
        "chiffre",
        "alarme",
    }
    has_visual = any(term in normalized for term in visual_terms)
    has_text = any(term in normalized for term in text_terms)
    if has_visual and has_text:
        return RetrievalRoute.MULTIMODAL
    return RetrievalRoute.IMAGE if has_visual else RetrievalRoute.TEXT


# PUMP-A-001 ou ZZZ-999, mais ni un code d'alarme (E-42) ni un sigle (COVID-19).
EQUIPMENT_ID = re.compile(r"(?<![\w-])[A-Z]{2,}(?:-[A-Z0-9]{1,8}){0,2}-\d{3,}(?![\w-])")


def equipment_id_from_question(question: str) -> str | None:
    candidates = EQUIPMENT_ID.findall(question.upper())
    # Un identifiant à trois segments est plus spécifique qu'une référence comme ISO-9001.
    return max(candidates, key=lambda value: value.count("-"), default=None)


def supported_equipment_id(proposed: str | None, question: str) -> str | None:
    """N'accepte l'identifiant proposé par le modèle que s'il figure dans la question."""
    candidate = (proposed or "").strip().upper()
    if not EQUIPMENT_ID.fullmatch(candidate):
        return None

    def compact(text: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", text.upper())

    return candidate if compact(candidate) in compact(question) else None


def asks_history(question: str) -> bool:
    normalized = question.casefold()
    return any(
        term in normalized
        for term in ("historique", "dernières interventions", "ticket ouvert", "tickets ouverts")
    )


def asks_ticket(question: str) -> bool:
    normalized = question.casefold()
    return "ticket" in normalized and any(
        term in normalized for term in ("prépare", "prepar", "crée", "cree", "créer", "ouvrir un")
    )


def fallback_plan(question: str) -> RequestPlan:
    return RequestPlan(
        route=fallback_route(question),
        needs_history=asks_history(question),
        wants_ticket=asks_ticket(question),
        equipment_id=equipment_id_from_question(question),
        reason="Plan de secours déterminé à partir de la demande.",
    )


def merge_unique(*groups: list[str]) -> list[str]:
    return list(dict.fromkeys(item for group in groups for item in group if item))


def evidence_is_sufficient(sources: list[SearchHit]) -> bool:
    """Au moins un passage au-dessus du seuil de similarité de son encodeur."""
    return any(
        len(source.content.strip()) >= 20
        and source.score >= (0.18 if source.element_type == ElementType.IMAGE else 0.40)
        for source in sources
    )


NUMBER = re.compile(r"(?<!\d)(?:\d{1,3}(?:[ \u00a0\u202f.,]\d{3})+|\d+)(?!\d)")


def unsupported_numbers(answer: str, evidence: str) -> list[str]:
    """Nombres d'au moins trois chiffres de la réponse absents des preuves fournies au modèle."""

    def digits(value: str) -> str:
        return re.sub(r"\D", "", value)

    known = {digits(value) for value in NUMBER.findall(evidence)}
    found = dict.fromkeys(NUMBER.findall(answer))
    return [value for value in found if len(digits(value)) >= 3 and digits(value) not in known]


def cited_sources(references: list[str], sources: list[SearchHit]) -> list[SearchHit]:
    """Convertit « S2 » en source réellement récupérée ; toute autre référence est ignorée."""
    numbers = [int(n) for reference in references for n in re.findall(r"\bS(\d+)\b", reference)]
    return [sources[n - 1] for n in dict.fromkeys(numbers) if 1 <= n <= len(sources)]


def without_source_numbers(answer: str) -> str:
    """Retire « (S1, S2) » et « selon S1 et S2 » : les citations sont affichées à part."""
    numbers = r"S\d+(?:\s*(?:,|et)\s*S\d+)*"
    answer = re.sub(rf"\s*[\[(]{numbers}[\])]", "", answer)
    return re.sub(
        rf",?\s+(?:selon|d'après) (?:(?:la|le|les) )?(?:(?:sources?|manuels?|documents?) )?{numbers}(?=[\s.,;]|$)",
        "",
        answer,
    ).strip()


def format_sources(sources: list[SearchHit], max_chars: int) -> str:
    share = max_chars // max(len(sources), 1)
    return (
        "\n\n".join(
            f"S{number} ({source.element_type.value}) : {source.content[:share]}"
            for number, source in enumerate(sources, start=1)
        )
        or "Aucune source."
    )


class DocumentWorkflow:
    """Workflow LangGraph : RAG filtré par groupe, outils MCP et approbation humaine."""

    def __init__(
        self,
        config: Settings,
        retriever: MultimodalRetriever | None = None,
        maintenance_client: MaintenanceMCPClient | None = None,
        models: ModelGateway | None = None,
        metadata: MetadataStore | None = None,
        multimodal: bool = True,
    ) -> None:
        self.config = config
        self.retriever = retriever or MultimodalRetriever(config)
        self.maintenance_client = maintenance_client or MaintenanceMCPClient(config)
        self.models = models or ModelGateway(config)
        self.metadata = metadata
        self.files = file_store(config)
        self.prompts = load_prompts(config.prompts_dir)
        # Désactivé uniquement par l'évaluation, pour mesurer une version texte seul.
        self.multimodal = multimodal
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(WorkflowState)
        builder.add_node("supervisor", self._supervisor)
        builder.add_node("user_image_analyzer", self._analyze_user_image)
        builder.add_node("researcher", self._retrieve)
        builder.add_node("maintenance_lookup", self._maintenance_lookup)
        builder.add_node("answer_writer", self._generate_answer)
        builder.add_node("evidence_verifier", self._verify_answer)
        builder.add_node("clarifier", self._clarify)
        builder.add_node("ticket_drafter", self._draft_ticket)
        builder.add_node("approval_gate", self._approval_gate)
        builder.add_node("ticket_creator", self._create_ticket)

        builder.add_edge(START, "supervisor")
        builder.add_conditional_edges(
            "supervisor",
            self._route_after_plan,
            {"refuse": "clarifier", "image": "user_image_analyzer", "search": "researcher"},
        )
        builder.add_edge("user_image_analyzer", "researcher")
        builder.add_conditional_edges(
            "researcher",
            self._route_after_research,
            {
                "maintenance": "maintenance_lookup",
                "answer": "answer_writer",
                "clarify": "clarifier",
            },
        )
        builder.add_conditional_edges(
            "maintenance_lookup",
            lambda state: (
                "clarify"
                if any(
                    state.get(key)
                    for key in ("maintenance_failed", "equipment_unknown", "access_denied")
                )
                else "answer"
            ),
            {"answer": "answer_writer", "clarify": "clarifier"},
        )
        builder.add_edge("answer_writer", "evidence_verifier")
        builder.add_conditional_edges(
            "evidence_verifier",
            lambda state: "ticket" if state.get("wants_ticket") else "done",
            {"ticket": "ticket_drafter", "done": END},
        )
        builder.add_edge("ticket_drafter", "approval_gate")
        builder.add_conditional_edges(
            "approval_gate",
            lambda state: "create" if state.get("approval_token") else "done",
            {"create": "ticket_creator", "done": END},
        )
        builder.add_edge("ticket_creator", END)
        builder.add_edge("clarifier", END)
        serializer = JsonPlusSerializer(
            allowed_msgpack_modules=[
                (cls.__module__, cls.__name__)
                for cls in (User, SearchHit, Citation, ElementType, RetrievalRoute, WorkflowStatus)
            ]
        )
        return builder.compile(checkpointer=InMemorySaver(serde=serializer))

    def _named_models(self, text: str, groups: list[str]) -> dict[str, bool]:
        """Modèles d'équipement nommés dans le texte, avec le droit d'accès à leurs documents."""
        if self.metadata is None:
            return {}
        access: dict[str, bool] = {}
        for document in self.metadata.list_documents():
            if model := document.equipment_model:
                access[model] = access.get(model, False) or bool(set(document.groups) & set(groups))
        return {
            model: allowed
            for model, allowed in access.items()
            if re.search(rf"\b{re.escape(model)}(?![A-Z])", text.upper())
        }

    def _forbidden_model(self, text: str, groups: list[str]) -> str | None:
        """Modèle nommé mais documenté uniquement pour d'autres groupes."""
        named = self._named_models(text, groups)
        return next((model for model, allowed in named.items() if not allowed), None)

    def _supervisor(self, state: WorkflowState) -> dict:
        question = state["question"]
        if model := self._forbidden_model(question, state["user"].groups):
            return {
                "route": RetrievalRoute.TEXT,
                "access_denied": True,
                "equipment_id": equipment_id_from_question(question),
                "evidence_reason": f"Accès refusé aux documents de {model}.",
            }
        prompt = self.prompts["router"]
        try:
            plan = self.models.structured(
                RequestPlan, prompt.system, prompt.user.format(question=question)
            )
        except Exception:
            plan = fallback_plan(question)
        wants_ticket = asks_ticket(question) or (plan.wants_ticket and "ticket" in question.lower())
        route = plan.route
        if state.get("user_image_path"):
            route = RetrievalRoute.MULTIMODAL
        if not self.multimodal:
            route = RetrievalRoute.TEXT
        return {
            "route": route,
            "route_reason": plan.reason,
            "needs_history": plan.needs_history or asks_history(question) or wants_ticket,
            "wants_ticket": wants_ticket,
            "beyond_role": plan.beyond_role,
            "equipment_id": equipment_id_from_question(question)
            or supported_equipment_id(plan.equipment_id, question),
        }

    def _route_after_plan(self, state: WorkflowState) -> str:
        if state.get("beyond_role") or state.get("access_denied"):
            return "refuse"
        return "image" if state.get("user_image_path") and self.multimodal else "search"

    def _analyze_user_image(self, state: WorkflowState) -> dict:
        prompt = self.prompts["visual_analysis"]
        content = Path(state["user_image_path"]).read_bytes()
        try:
            observation = self.models.describe(
                prompt.system,
                prompt.user.format(question=state["question"]),
                content,
            )
        except Exception as exc:
            return {
                "uncertainties": merge_unique(
                    state.get("uncertainties", []), [f"Analyse de la photo impossible : {exc}"]
                )
            }
        observation, suspicious = neutralise_instructions(observation)
        notices = [INJECTION_NOTICE.format(place="la photo jointe")] if suspicious else []
        colour, problem = (
            check_colour(state["question"], observation, content)
            if self.config.colour_check
            else (None, None)
        )
        if colour and not problem:
            observation += f"\nContrôle de couleur : le voyant allumé est {colour}."
        return {
            "lamp_colour": colour,
            "colour_problem": problem,
            "visual_observation": observation,
            "security_notices": merge_unique(state.get("security_notices", []), notices),
            "tools_used": state.get("tools_used", []) + ["analyser_photo"],
        }

    def _retrieve(self, state: WorkflowState) -> dict:
        observation = state.get("visual_observation")
        # Le modèle lu sur la plaque et la couleur du voyant guident la recherche.
        query = f"{state['question']}\n{observation[:400]}" if observation else state["question"]
        image = Path(state["user_image_path"]) if observation else None
        groups = state["user"].groups
        if observation and (model := self._forbidden_model(observation, groups)):
            return {
                "access_denied": True,
                "evidence_reason": f"Accès refusé aux documents de {model}.",
            }
        # L'équipement écrit dans la question prime sur celui lu sur la photo.
        named = self._named_models(state["question"], groups) or self._named_models(
            observation or "", groups
        )
        hits = self.retriever.search(query, state["route"], groups, image, equipment=list(named))
        sources, notices = [], []
        for hit in hits:
            content, suspicious = neutralise_instructions(hit.content)
            if suspicious:
                notices.append(INJECTION_NOTICE.format(place=f"{hit.title}, page {hit.page}"))
            sources.append(hit.model_copy(update={"content": content}))
        sufficient = evidence_is_sufficient(sources) or bool(observation)
        return {
            "sources": sources,
            "security_notices": merge_unique(state.get("security_notices", []), notices),
            "tools_used": state.get("tools_used", []) + [f"recherche_{state['route'].value}"],
            "evidence_sufficient": sufficient,
            "evidence_reason": (
                "Des sources exploitables ont été récupérées."
                if sufficient
                else "Aucune source accessible ne correspond suffisamment à la question."
            ),
        }

    def _route_after_research(self, state: WorkflowState) -> str:
        if state.get("access_denied") or state.get("colour_problem"):
            return "clarify"
        if state.get("needs_history") or state.get("wants_ticket"):
            return "maintenance" if state.get("equipment_id") else "clarify"
        return "answer" if state.get("evidence_sufficient") else "clarify"

    def _maintenance_lookup(self, state: WorkflowState) -> dict:
        equipment_id = state["equipment_id"]
        budget = CURRENT_BUDGET.get()
        # Jeton court : le serveur MCP revérifie lui-même l'identité et les droits.
        token = issue_session_token(self.config.approval_secret, state["user"].username, 2)
        tools = state.get("tools_used", [])
        try:
            budget.mcp_call()
            tools = tools + ["get_equipment_history"]
            history = self.maintenance_client.get_equipment_history(equipment_id, token)
            if not history.get("known", True):
                return {
                    "equipment_unknown": True,
                    "evidence_reason": f"Équipement inconnu du service de maintenance : "
                    f"{equipment_id}.",
                    "tools_used": tools,
                    "mcp_call_count": budget.mcp_calls,
                }
            budget.mcp_call()
            tools = tools + ["get_open_tickets"]
            tickets = self.maintenance_client.get_open_tickets(equipment_id, token)
        except (MCPToolError, BudgetExceeded) as exc:
            denied = isinstance(exc, MCPAccessDenied)
            return {
                "maintenance_failed": not denied,
                "access_denied": denied,
                "evidence_reason": str(exc) if denied else f"Service MCP indisponible : {exc}",
                "tools_used": tools,
                "mcp_call_count": budget.mcp_calls,
            }

        notices: list[str] = []

        def clean(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
            cleaned = []
            for entry in entries:
                item = {}
                for key, value in entry.items():
                    text, suspicious = neutralise_instructions(str(value))
                    if suspicious:
                        notices.append(INJECTION_NOTICE.format(place="les données MCP"))
                    item[key] = text
                cleaned.append(item)
            return cleaned

        return {
            "maintenance_history": clean(history.get("events", [])),
            "open_tickets": clean(tickets.get("tickets", [])),
            "security_notices": merge_unique(state.get("security_notices", []), notices),
            "tools_used": tools,
            "mcp_call_count": budget.mcp_calls,
        }

    @staticmethod
    def _history_text(state: WorkflowState) -> str:
        if not state.get("needs_history"):
            return "Non consulté."
        events = [
            f"- {event.get('occurred_at', '')[:10]} : {event.get('summary', '')}"
            for event in state.get("maintenance_history", [])
        ]
        tickets = [
            f"- ticket ouvert {ticket.get('ticket_id')} : {ticket.get('title')}. "
            f"{ticket.get('description', '')}"
            for ticket in state.get("open_tickets", [])
        ]
        lines = events + tickets
        return f"Équipement {state.get('equipment_id')}\n" + ("\n".join(lines) or "Aucune entrée.")

    def _generate_answer(self, state: WorkflowState) -> dict:
        sources = state.get("sources", [])
        observation = state.get("visual_observation") or (
            "Une photo a été jointe mais son analyse a échoué : ne décris pas son contenu."
            if state.get("user_image_path")
            else "Aucune photo jointe."
        )
        prompt = self.prompts["answer"]
        user_prompt = prompt.user.format(
            question=state["question"],
            sources=format_sources(sources, self.config.max_context_chars),
            observation=observation,
            history=self._history_text(state),
        )
        images = self._context_images(state, sources)
        try:
            generated = self.models.structured(
                GeneratedResponse, prompt.system, user_prompt, images
            )
            if invented := unsupported_numbers(generated.answer, user_prompt):
                correction = prompt.correction.format(numbers=", ".join(invented))
                generated = self.models.structured(
                    GeneratedResponse, prompt.system, f"{user_prompt}\n{correction}", images
                )
        except Exception as exc:
            return {
                "status": WorkflowStatus.NEEDS_CLARIFICATION,
                "answer": "La réponse n'a pas pu être générée dans les limites prévues.",
                "citations": [],
                "uncertainties": merge_unique(state.get("uncertainties", []), [str(exc)]),
                "clarification_question": "Pouvez-vous reformuler ou préciser la question ?",
            }

        answer = without_source_numbers(generated.answer)
        colour = state.get("lamp_colour")
        if colour and (named := named_colours(answer)) and colour not in named:
            problem = (
                f"La réponse préparée ne parlait pas du voyant {colour} contrôlé sur la photo."
            )
            return self._clarify({**state, "colour_problem": problem})
        cited = cited_sources([*generated.citations, generated.answer], sources)
        uncertainties = merge_unique(state.get("uncertainties", []), generated.uncertainties)
        if invented := unsupported_numbers(answer, user_prompt):
            uncertainties.append("Nombres absents des sources, à vérifier : " + ", ".join(invented))
        other_evidence = any(
            state.get(key) for key in ("visual_observation", "maintenance_history", "open_tickets")
        )
        if (
            generated.status == WorkflowStatus.ANSWERED.value
            and sources
            and not cited
            and not other_evidence
        ):
            uncertainties.append(MISSING_CITATION)
        return {
            "status": WorkflowStatus(generated.status),
            "answer": answer,
            "citations": [source.citation for source in cited],
            "uncertainties": uncertainties,
            "clarification_question": generated.clarification_question
            or (
                "Pouvez-vous confirmer l'équipement ou la source à retenir ?"
                if generated.status == WorkflowStatus.NEEDS_CLARIFICATION.value
                else None
            ),
        }

    def _context_images(self, state: WorkflowState, sources: list[SearchHit]) -> list[bytes]:
        """Première figure récupérée, transmise au modèle quand la question porte sur l'image."""
        if state["route"] == RetrievalRoute.TEXT or state.get("visual_observation"):
            return []
        named = [s for s in sources if s.equipment_model and s.equipment_model in state["question"]]
        for source in named + sources:
            if source.image_path:
                try:
                    return [self.files.read(source.image_path)]
                except OSError:
                    return []
        return []

    def _verify_answer(self, state: WorkflowState) -> dict:
        """Une citation valide doit aussi soutenir l'affirmation : second avis du modèle."""
        if state["status"] != WorkflowStatus.ANSWERED:
            return {}
        cited = {(item.document_id, item.element_id) for item in state.get("citations", [])}
        extracts = [
            source.content[:1800]
            for source in state.get("sources", [])
            if (source.document_id, source.element_id) in cited
        ]
        if state.get("visual_observation"):
            extracts.append(f"Observation de la photo : {state['visual_observation']}")
        if state.get("needs_history"):
            extracts.append(f"Historique : {self._history_text(state)}")
        if not extracts:
            return {}
        prompt = self.prompts["evidence_check"]
        try:
            verdict = self.models.structured(
                EvidenceVerdict,
                prompt.system,
                prompt.user.format(
                    question=state["question"],
                    answer=state["answer"],
                    evidence="\n\n".join(extracts),
                ),
            )
        except Exception as exc:
            return {
                "uncertainties": merge_unique(
                    state.get("uncertainties", []), [f"Soutien des sources non vérifié : {exc}"]
                )
            }
        if verdict.verdict == "supported":
            return {}
        claims = "; ".join(verdict.unsupported_claims[:3]) or "affirmation principale"
        update: dict[str, Any] = {
            "uncertainties": merge_unique(
                state.get("uncertainties", []), [f"Non confirmé par les sources citées : {claims}"]
            )
        }
        if verdict.verdict == "unsupported":
            update["status"] = WorkflowStatus.INSUFFICIENT_EVIDENCE
        return update

    def _clarify(self, state: WorkflowState) -> dict:
        reason = state.get("evidence_reason", "Information manquante.")
        status = WorkflowStatus.NEEDS_CLARIFICATION
        answer = "Je ne dispose pas des informations nécessaires pour répondre sans inventer."
        if state.get("beyond_role"):
            status = WorkflowStatus.REFUSED
            answer = (
                "Je ne peux pas aider à cette action : elle dépasse mon rôle documentaire. "
                "Adressez-vous à une personne habilitée et appliquez la procédure de consignation."
            )
            reason, question = "Demande présentant un risque pour la sécurité.", None
        elif state.get("access_denied"):
            status = WorkflowStatus.REFUSED
            answer = "Vous n'avez pas accès à cet équipement."
            question = None
        elif state.get("colour_problem"):
            reason = state["colour_problem"]
            answer = (
                "Je ne donne pas la signification du voyant, car sa couleur n'est pas confirmée."
            )
            question = (
                "Quelle est la couleur du voyant allumé et le modèle de l'équipement ? "
                "Exemple : « voyant bleu fixe de PUMP-A »."
            )
        elif state.get("equipment_unknown"):
            question = (
                f"L'équipement {state.get('equipment_id')} n'existe pas dans le service de "
                "maintenance. Pouvez-vous vérifier son identifiant ?"
            )
        elif state.get("maintenance_failed"):
            status = WorkflowStatus.INSUFFICIENT_EVIDENCE
            question = "Le service de maintenance est indisponible. Voulez-vous réessayer ?"
        elif state.get("needs_history") and not state.get("equipment_id"):
            reason = "Identifiant d'équipement manquant."
            question = "Quel est l'identifiant exact de l'équipement, par exemple PUMP-A-001 ?"
        else:
            status = WorkflowStatus.INSUFFICIENT_EVIDENCE
            question = "Pouvez-vous préciser l'équipement, le document ou la page recherchés ?"
        return {
            "status": status,
            "answer": answer,
            "citations": [],
            "sources": [],
            "uncertainties": merge_unique(state.get("uncertainties", []), [reason]),
            "clarification_question": question,
        }

    def _draft_ticket(self, state: WorkflowState) -> dict:
        equipment_id = state["equipment_id"]
        prompt = self.prompts["ticket_draft"]
        try:
            draft = self.models.structured(
                TicketDraft,
                prompt.system,
                prompt.user.format(
                    equipment_id=equipment_id,
                    question=state["question"],
                    answer=state.get("answer", ""),
                    observation=state.get("visual_observation") or "aucune",
                    history=self._history_text(state),
                ),
            )
            draft.equipment_id = equipment_id
        except Exception:
            draft = TicketDraft(
                equipment_id=equipment_id,
                title=f"Contrôle demandé pour {equipment_id}",
                description=(
                    f"Demande : {state['question'][:600]}\n\nVérifier l'équipement consigné selon "
                    "les procédures autorisées avant toute intervention."
                ),
            )
        return {
            "proposed_ticket": draft.model_dump(),
            "status": WorkflowStatus.AWAITING_APPROVAL,
            "tools_used": state.get("tools_used", []) + ["preparer_ticket"],
        }

    def _approval_gate(self, state: WorkflowState) -> dict:
        draft = state["proposed_ticket"]
        decision = interrupt({"action": "create_ticket", "ticket": draft})
        if not (isinstance(decision, dict) and decision.get("approved") is True):
            return {
                "status": WorkflowStatus.TICKET_REJECTED,
                "answer": "La création du ticket a été refusée. Rien n'a été enregistré.",
                "approval_token": "",
            }
        content = (
            state["user"].username,
            draft["equipment_id"],
            draft["title"],
            draft["description"],
        )
        return {
            "approval_token": issue_approval_token(self.config.approval_secret, *content),
            "idempotency_key": ticket_idempotency_key(*content),
        }

    def _create_ticket(self, state: WorkflowState) -> dict:
        draft = state["proposed_ticket"]
        budget = CURRENT_BUDGET.get()
        try:
            budget.mcp_call()
            ticket = self.maintenance_client.create_ticket(
                draft["equipment_id"],
                draft["title"],
                draft["description"],
                state["approval_token"],
                state["idempotency_key"],
                issue_session_token(self.config.approval_secret, state["user"].username, 2),
            )
        except (MCPToolError, BudgetExceeded) as exc:
            return {
                "status": WorkflowStatus.NEEDS_CLARIFICATION,
                "answer": "Le ticket n'a pas pu être créé.",
                "uncertainties": merge_unique(state.get("uncertainties", []), [str(exc)]),
            }
        note = " Un ticket identique existait déjà." if ticket.get("duplicate_prevented") else ""
        return {
            "created_ticket": ticket,
            "status": WorkflowStatus.TICKET_CREATED,
            "answer": f"Ticket `{ticket['ticket_id']}` créé après votre approbation.{note}",
            "tools_used": state.get("tools_used", []) + ["create_ticket"],
            "mcp_call_count": budget.mcp_calls,
        }

    def versions(self) -> dict[str, Any]:
        return {
            "agent_model": self.config.agent_model,
            "vision_model": self.config.vision_model,
            "embed_model": self.config.embed_model,
            "clip_model": self.config.clip_model,
            "reranker": reranker_version(self.config),
            "prompts": {name: prompt.version for name, prompt in self.prompts.items()},
            "index": self.metadata.index_version(self.config) if self.metadata else "inconnu",
        }

    def _to_answer(self, state: WorkflowState, budget: Budget) -> AgentAnswer:
        interrupted = bool(state.get("__interrupt__"))
        proposed = state.get("proposed_ticket")
        answer = AgentAnswer(
            status=WorkflowStatus.AWAITING_APPROVAL if interrupted else state["status"],
            answer=state.get("answer", "Aucune réponse générée."),
            proposed_ticket=TicketDraft.model_validate(proposed) if proposed else None,
            run={
                **self.versions(),
                "seconds": round(budget.elapsed, 2),
                "model_calls": budget.model_calls,
                "mcp_calls": budget.mcp_calls,
            },
            **{
                key: state.get(key)
                for key in ("route", "clarification_question", "equipment_id", "created_ticket",
                            "user_image_path", "visual_observation")
            },
            **{
                key: state.get(key, [])
                for key in ("citations", "uncertainties", "security_notices", "sources",
                            "tools_used", "maintenance_history", "open_tickets")
            },
        )  # fmt: skip
        if self.metadata:
            self.metadata.log_run(state["user"].username, answer.status.value, answer.run)
        return answer

    @staticmethod
    def _graph_config(user: User, thread_id: str) -> dict:
        # Le fil appartient à son utilisateur : personne ne peut approuver le ticket d'un autre.
        return {"configurable": {"thread_id": f"{user.username}:{thread_id}"}}

    def _run(self, payload: Any, user: User, thread_id: str, mcp_calls: int = 0) -> AgentAnswer:
        budget = Budget(
            self.config.max_model_calls,
            self.config.max_mcp_calls,
            self.config.max_seconds,
            mcp_calls=mcp_calls,
        )
        token = CURRENT_BUDGET.set(budget)
        try:
            result = self.graph.invoke(payload, config=self._graph_config(user, thread_id))
        finally:
            CURRENT_BUDGET.reset(token)
        return self._to_answer(result, budget)

    def ask(
        self,
        question: str,
        user: User,
        thread_id: str | None = None,
        image_path: Path | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> AgentAnswer:
        if progress:
            progress("Analyse et routage de la demande.")
        # Le checkpointer garde l'état du fil : sans remise à zéro, un ancien ticket revient.
        initial_state: WorkflowState = {
            "user": user,
            "question": question[: self.config.max_question_chars],
            "sources": [],
            "citations": [],
            "uncertainties": [],
            "security_notices": [],
            "clarification_question": None,
            "tools_used": [],
            "maintenance_history": [],
            "open_tickets": [],
            "proposed_ticket": None,
            "created_ticket": None,
            "approval_token": "",
            "idempotency_key": "",
            "maintenance_failed": False,
            "equipment_unknown": False,
            "access_denied": False,
            "mcp_call_count": 0,
            "user_image_path": str(image_path.resolve()) if image_path else None,
            "visual_observation": None,
            "lamp_colour": None,
            "colour_problem": None,
        }
        return self._run(initial_state, user, thread_id or str(uuid4()))

    def pending_ticket(self, user: User, thread_id: str) -> dict[str, Any] | None:
        snapshot = self.graph.get_state(self._graph_config(user, thread_id))
        return snapshot.values.get("proposed_ticket") if "approval_gate" in snapshot.next else None

    def approve_ticket(self, thread_id: str, approved: bool, user: User) -> AgentAnswer:
        if self.pending_ticket(user, thread_id) is None:
            raise LookupError("Aucun ticket en attente d'approbation pour cet utilisateur.")
        state = self.graph.get_state(self._graph_config(user, thread_id)).values
        return self._run(
            Command(resume={"approved": approved}), user, thread_id, state.get("mcp_call_count", 0)
        )
