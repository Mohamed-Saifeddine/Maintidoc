import sys

import pytest

from maintidoc.config import ROOT_DIR

sys.path.insert(0, str(ROOT_DIR / "scripts"))

from evaluate import mentions


@pytest.mark.parametrize(
    ("answer", "expected", "found"),
    [
        ("Le filtre d'aspiration est encrassé.", "filtre d'aspiration encrassé", True),
        ("Le filtre est neuf. L'aspiration est coupée.", "filtre d'aspiration encrassé", False),
        ("La pression atteint 9 bar.", "7 bar", False),
        ("La pression atteint 7 bar.", "7 bar", True),
        ("La référence est PB-4234-6.", "PB-4234-5", False),
    ],
)
def test_judge_accepts_rewording_but_not_other_values(answer, expected, found) -> None:
    assert mentions(answer, expected) is found
