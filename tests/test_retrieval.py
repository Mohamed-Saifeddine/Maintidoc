import pytest

from maintidoc.models import ElementType, SearchHit
from maintidoc.retrieval import pages_from_question, reciprocal_rank_fusion


def hit(element_id: str, score: float = 0.5) -> SearchHit:
    return SearchHit(
        document_id="doc",
        file_name="report.pdf",
        page=1,
        element_id=element_id,
        element_type=ElementType.TEXT,
        content="contenu",
        score=score,
    )


def test_rrf_prioritises_hit_present_in_both_rankings() -> None:
    fused = reciprocal_rank_fusion([[hit("a"), hit("b")], [hit("b"), hit("c")]])
    assert fused[0].element_id == "b"
    assert len(fused) == 3


@pytest.mark.parametrize(
    ("question", "pages"),
    [
        ("Que montre la carte de la page 16 ?", [16]),
        ("Compare les pages 3 et 5", [3, 5]),
        ("Résume les pages 3 à 5", [3, 4, 5]),
        ("Voir p. 7", [7]),
        ("Combien d'enfants en 2024 ?", []),
    ],
)
def test_pages_named_in_question(question: str, pages: list[int]) -> None:
    assert pages_from_question(question) == pages
