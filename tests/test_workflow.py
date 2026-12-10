from maintidoc.models import ElementType, RetrievalRoute, SearchHit
from maintidoc.workflow import evidence_is_sufficient, fallback_route, filter_citations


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
