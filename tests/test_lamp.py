import pytest

from maintidoc.config import ROOT_DIR
from maintidoc.lamp import check_colour, lit_colour

PHOTOS = ROOT_DIR / "data" / "evaluation" / "photos"
QUESTION = "Que signifie ce voyant allumé ?"
MISREAD = (
    "Panneau PUMP-D. Le voyant rouge est allumé en continu, tandis que les autres sont éteints."
)
RIGHT = "Panneau PUMP-D. Le voyant bleu est allumé en continu, tandis que les autres sont éteints."


@pytest.mark.parametrize("colour", ["bleu", "orange", "rouge"])
def test_lit_lamp_is_not_confused_with_emergency_stop(colour) -> None:
    assert lit_colour((PHOTOS / f"pump_a_{colour}.png").read_bytes()) == colour


def test_blurred_photo_gives_no_colour() -> None:
    assert lit_colour((PHOTOS / "illisible.png").read_bytes()) is None


def test_disagreement_asks_for_confirmation() -> None:
    photo = (PHOTOS / "controle_pump_d_bleu.jpg").read_bytes()
    assert "ne concordent pas" in check_colour(QUESTION, MISREAD, photo)[1]
    assert check_colour(QUESTION, RIGHT, photo) == ("bleu", None)


def test_check_is_skipped_when_colour_is_given_or_irrelevant() -> None:
    photo = (PHOTOS / "controle_pump_d_bleu.jpg").read_bytes()
    assert check_colour("Que signifie le voyant bleu ?", MISREAD, photo) == (None, None)
    assert check_colour("Quel est cet équipement ?", MISREAD, photo) == (None, None)
