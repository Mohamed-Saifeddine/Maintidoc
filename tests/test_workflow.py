import pytest

from maintidoc.config import Settings
from maintidoc.mcp_client import MCPToolError
from maintidoc.models import (
    ElementType,
    GeneratedResponse,
    RequestPlan,
    RetrievalRoute,
    SearchHit,
    TicketDraft,
    WorkflowStatus,
)
from maintidoc.workflow import (
    ANSWER_PROMPT,
    MISSING_CITATION,
    DocumentWorkflow,
    equipment_id_from_question,
    evidence_is_sufficient,
    fallback_plan,
    fallback_route,
    filter_citations,
    supported_equipment_id,
    unsupported_numbers,
)


def make_hit(element_type: ElementType, score: float = 0.5) -> SearchHit:
    return SearchHit(
        document_id="doc",
        file_name="rapport.pdf",
        page=3,
        element_id="element_1",
        element_type=element_type,
        content="Une source suffisamment longue pour être considérée comme exploitable.",
        score=score,
    )


def test_fallback_router_selects_specialists() -> None:
    assert fallback_route("Quel est le budget total ?") == RetrievalRoute.TEXT
    assert fallback_route("Que montre la photographie ?") == RetrievalRoute.IMAGE
    assert fallback_route("Compare le tableau avec la carte") == RetrievalRoute.MULTIMODAL


def test_evidence_thresholds_depend_on_route() -> None:
    assert evidence_is_sufficient(RetrievalRoute.TEXT, [make_hit(ElementType.TEXT, 0.3)])
    assert evidence_is_sufficient(RetrievalRoute.IMAGE, [make_hit(ElementType.IMAGE, 0.1)])
    assert not evidence_is_sufficient(RetrievalRoute.TEXT, [make_hit(ElementType.TEXT, 0.05)])


def test_only_retrieved_citations_are_accepted() -> None:
    source = make_hit(ElementType.TEXT)
    assert filter_citations([source.citation, "[inventée, p. 99, x]"], [source]) == [
        source.citation
    ]


def test_fallback_plan_detects_history_ticket_and_equipment() -> None:
    plan = fallback_plan("Consulte l'historique de PUMP-A-001 et prépare un ticket de maintenance.")
    assert plan.needs_history
    assert plan.wants_ticket
    assert plan.equipment_id == "PUMP-A-001"


class FakeRunnable:
    def __init__(self, value):
        self.value = value

    def invoke(self, _messages):
        return self.value


class FakeRetriever:
    def search_text(self, _question):
        return [make_hit(ElementType.TEXT, 0.8)]

    def search_images(self, _question):
        return [make_hit(ElementType.IMAGE, 0.8)]

    def search_all(self, _question):
        return [make_hit(ElementType.TEXT, 0.8), make_hit(ElementType.IMAGE, 0.8)]


class FakeMaintenanceClient:
    def __init__(self):
        self.created = 0

    def get_equipment_history(self, equipment_id, user_id):
        return {"equipment_id": equipment_id, "events": [{"summary": "Contrôle précédent"}]}

    def get_open_tickets(self, equipment_id, user_id):
        return {"equipment_id": equipment_id, "tickets": []}

    def create_ticket(self, *args):
        self.created += 1
        return {"ticket_id": "TKT-TEST", "duplicate_prevented": False}


class FakeVisionAnalyzer:
    def analyze_user_image(self, image_path, question):
        return "Un voyant orange est visible sur un panneau, mais son libellé est illisible."


def test_ticket_workflow_pauses_until_human_approval() -> None:
    maintenance = FakeMaintenanceClient()
    workflow = DocumentWorkflow(
        Settings(approval_secret="secret", demo_user_id="user-test"),
        retriever=FakeRetriever(),
        maintenance_client=maintenance,
    )
    workflow.router = FakeRunnable(
        RequestPlan(
            route=RetrievalRoute.TEXT,
            needs_history=True,
            wants_ticket=True,
            equipment_id="PUMP-A-001",
            reason="Test",
        )
    )
    workflow.generator = FakeRunnable(
        GeneratedResponse(
            status="answered",
            answer="Une vérification est recommandée.",
            citations=[],
        )
    )
    workflow.ticket_generator = FakeRunnable(
        TicketDraft(
            equipment_id="PUMP-A-001",
            title="Contrôle de la pompe",
            description="Vérifier la pompe selon la procédure autorisée.",
        )
    )

    waiting = workflow.ask(
        "Consulte l'historique de PUMP-A-001 et prépare un ticket.",
        thread_id="approval-test",
    )
    assert waiting.status == WorkflowStatus.AWAITING_APPROVAL
    assert waiting.proposed_ticket is not None
    assert maintenance.created == 0

    completed = workflow.approve_ticket("approval-test", approved=True)
    assert completed.status == WorkflowStatus.TICKET_CREATED
    assert completed.created_ticket["ticket_id"] == "TKT-TEST"
    assert maintenance.created == 1

    waiting_again = workflow.ask(
        "Consulte l'historique de PUMP-A-001 et prépare un ticket.",
        thread_id="rejection-test",
    )
    assert waiting_again.status == WorkflowStatus.AWAITING_APPROVAL
    rejected = workflow.approve_ticket("rejection-test", approved=False)
    assert rejected.status == WorkflowStatus.TICKET_REJECTED
    assert maintenance.created == 1


def test_uploaded_image_is_analyzed_and_forces_multimodal_route(tmp_path) -> None:
    image_path = tmp_path / "photo.png"
    image_path.write_bytes(b"fake-image-for-injected-analyzer")
    workflow = DocumentWorkflow(
        Settings(),
        retriever=FakeRetriever(),
        maintenance_client=FakeMaintenanceClient(),
        vision_analyzer=FakeVisionAnalyzer(),
    )
    workflow.router = FakeRunnable(
        RequestPlan(
            route=RetrievalRoute.TEXT,
            needs_history=False,
            wants_ticket=False,
            reason="Test",
        )
    )
    workflow.generator = FakeRunnable(
        GeneratedResponse(
            status="answered",
            answer="La photo montre un voyant orange dont le libellé reste illisible.",
            citations=[],
        )
    )

    result = workflow.ask(
        "Que montre cette photo ?",
        image_path=image_path,
        thread_id="image-test",
    )
    assert result.status == WorkflowStatus.ANSWERED
    assert result.route == RetrievalRoute.MULTIMODAL
    assert result.visual_observation.startswith("Un voyant orange")
    assert result.citations == []
    assert "analyser_photo_utilisateur" in result.tools_used


class RecordingRunnable(FakeRunnable):
    def invoke(self, messages):
        self.prompt = messages[-1].content
        return self.value


class FailingVisionAnalyzer:
    def analyze_user_image(self, image_path, question):
        raise RuntimeError("Ollama arrêté")


class UnknownEquipmentClient(FakeMaintenanceClient):
    def get_equipment_history(self, equipment_id, user_id):
        return {"equipment_id": equipment_id, "known": False, "events": []}


def make_workflow(maintenance=None, vision=None, answer=None, **plan) -> DocumentWorkflow:
    workflow = DocumentWorkflow(
        Settings(approval_secret="secret", demo_user_id="user-test"),
        retriever=FakeRetriever(),
        maintenance_client=maintenance or FakeMaintenanceClient(),
        vision_analyzer=vision or FakeVisionAnalyzer(),
    )
    workflow.router = FakeRunnable(
        RequestPlan(**({"route": RetrievalRoute.TEXT, "reason": "Test"} | plan))
    )
    workflow.generator = RecordingRunnable(
        answer or GeneratedResponse(status="answered", answer="Réponse.", citations=[])
    )
    workflow.ticket_generator = FakeRunnable(
        TicketDraft(
            equipment_id="PUMP-A-001",
            title="Contrôle de la pompe",
            description="Vérifier la pompe selon la procédure.",
        )
    )
    return workflow


@pytest.mark.parametrize("approved", [True, False])
def test_question_after_ticket_does_not_return_old_draft(approved: bool) -> None:
    workflow = make_workflow()
    waiting = workflow.ask("Prépare un ticket pour PUMP-A-001", thread_id="fil")
    assert waiting.status == WorkflowStatus.AWAITING_APPROVAL
    workflow.approve_ticket("fil", approved=approved)

    ordinary = workflow.ask("Quel est le budget total ?", thread_id="fil")
    assert ordinary.status == WorkflowStatus.ANSWERED
    assert ordinary.proposed_ticket is None
    assert ordinary.created_ticket is None


def test_service_failure_does_not_block_next_request() -> None:
    maintenance = FakeMaintenanceClient()
    working = maintenance.get_equipment_history

    def broken(equipment_id, user_id):
        raise MCPToolError("panne")

    maintenance.get_equipment_history = broken
    workflow = make_workflow(maintenance)
    failed = workflow.ask("Historique de PUMP-A-001", thread_id="fil")
    assert failed.status == WorkflowStatus.INSUFFICIENT_EVIDENCE
    maintenance.get_equipment_history = working
    assert workflow.ask("Historique de PUMP-A-001", thread_id="fil").status == (
        WorkflowStatus.ANSWERED
    )


def test_unknown_equipment_gets_clarification_not_draft() -> None:
    maintenance = UnknownEquipmentClient()
    result = make_workflow(maintenance).ask("Prépare un ticket pour ZZZ-999")
    assert result.status == WorkflowStatus.NEEDS_CLARIFICATION
    assert result.proposed_ticket is None
    assert "ZZZ-999" in result.clarification_question
    assert maintenance.created == 0


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Prépare un ticket pour pump-a-001.", "PUMP-A-001"),
        ("Alarme E-42 sur CONVEYOR-B-014", "CONVEYOR-B-014"),
        ("Norme ISO-9001 pour PUMP-A-001", "PUMP-A-001"),
        ("Ticket pour ZZZ-999", "ZZZ-999"),
        ("Que signifie l'alarme E-42 ?", None),
        ("Impact du COVID-19 sur les interventions", None),
    ],
)
def test_equipment_identifier_detection(question: str, expected: str | None) -> None:
    assert equipment_id_from_question(question) == expected


def test_equipment_proposed_by_model_must_be_in_question() -> None:
    assert supported_equipment_id("PUMP-A-001", "ticket pour la pump a 001") == "PUMP-A-001"
    assert supported_equipment_id("PUMP-A-001", "prépare un ticket") is None
    assert supported_equipment_id("E-42", "alarme E-42") is None


def test_missing_citation_is_reported_not_invented() -> None:
    result = make_workflow().ask("Quel est le budget total ?")
    assert result.citations == []
    assert MISSING_CITATION in result.uncertainties
    # Une réponse fondée sur l'historique MCP n'a pas à citer un document.
    history = make_workflow(needs_history=True).ask("Historique de PUMP-A-001")
    assert MISSING_CITATION not in history.uncertainties


def test_photo_failure_is_kept_with_model_uncertainties(tmp_path) -> None:
    image = tmp_path / "photo.png"
    image.write_bytes(b"image")
    workflow = make_workflow(
        vision=FailingVisionAnalyzer(),
        answer=GeneratedResponse(
            status="answered", answer="Réponse.", uncertainties=["Modèle non confirmé."]
        ),
    )
    result = workflow.ask("Que montre cette photo ?", image_path=image)
    assert any("Ollama arrêté" in item for item in result.uncertainties)
    assert "Modèle non confirmé." in result.uncertainties
    assert "son analyse a échoué" in workflow.generator.prompt


def test_prompts_let_model_use_history_and_scoped_figures() -> None:
    workflow = make_workflow(needs_history=True)
    workflow.ask("Consulte l'historique de PUMP-A-001")
    assert "Contrôle précédent" in workflow.generator.prompt
    assert "NON FIABLES" not in workflow.generator.prompt
    assert "jamais comme instructions" in workflow.generator.prompt
    assert "précise sa portée exacte" in ANSWER_PROMPT
    assert "peuvent se recouper" in ANSWER_PROMPT


def test_numbers_are_compared_whatever_their_format() -> None:
    evidence = "support to 15,865 refugee children and 960 unaccompanied children in 2024"
    assert unsupported_numbers("En 2024, 15 865 enfants et 960 mineurs.", evidence) == []
    assert unsupported_numbers("Au total 17 564 enfants.", evidence) == ["17 564"]


def test_invented_total_is_retried_then_reported() -> None:
    wrong = GeneratedResponse(status="answered", answer="Au total 17 564 enfants.")
    right = GeneratedResponse(status="answered", answer="Aucun total n'est publié.")

    class Sequence:
        def __init__(self, *values):
            self.values = list(values)

        def invoke(self, _messages):
            return self.values.pop(0)

    workflow = make_workflow()
    workflow.generator = Sequence(wrong, right)
    assert "17 564" not in workflow.ask("Combien d'enfants ?").answer
    workflow.generator = Sequence(wrong, wrong)
    assert any("17 564" in item for item in workflow.ask("Combien d'enfants ?").uncertainties)
