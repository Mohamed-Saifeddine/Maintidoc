from maintidoc.config import Settings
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
    DocumentWorkflow,
    evidence_is_sufficient,
    fallback_plan,
    fallback_route,
    filter_citations,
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
