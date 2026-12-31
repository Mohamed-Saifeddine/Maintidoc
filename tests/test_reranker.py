import json
from dataclasses import replace

import pytest

from maintidoc.config import ROOT_DIR
from maintidoc.reranker import reranker_source, reranker_version

DATA = ROOT_DIR / "data" / "reranker"


def rows(name: str) -> list[dict]:
    lines = (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@pytest.fixture
def selected(config, tmp_path):
    def choose(variant: str, weights: bool = False):
        folder = tmp_path / "models" / "reranker"
        (folder / "adapte").mkdir(parents=True)
        (folder / "selection.json").write_text(json.dumps({"variant": variant}))
        if weights:
            (folder / "adapte" / "config.json").write_text("{}")
        return replace(config, root_dir=tmp_path, reranker_enabled=True, reranker_checkpoint="")

    return choose


def test_variant_selected_on_validation_is_used(selected) -> None:
    config = selected("adapte", weights=True)
    assert reranker_source(config).endswith("models/reranker/adapte")
    assert reranker_version(config) == "adapte:adapte"


def test_search_order_is_kept_without_adapted_weights(selected) -> None:
    assert reranker_source(selected("adapte")) is None


def test_original_model_is_used_when_selected(selected) -> None:
    config = selected("origine")
    assert reranker_source(config) == config.reranker_model


def test_reranker_is_skipped_when_it_does_not_help(selected) -> None:
    assert reranker_source(selected("sans_reranker")) is None


def test_no_equipment_model_is_shared_between_splits() -> None:
    models = {n: {r["model"] for r in rows(n)} for n in ("train", "validation", "test")}
    assert not models["train"] & models["validation"]
    assert not models["test"] & (models["train"] | models["validation"])


def test_no_question_or_positive_is_shared_between_splits() -> None:
    train, held_out = rows("train"), rows("validation") + rows("test")
    for key in ("question", "positive"):
        assert not {r[key] for r in train} & {r[key] for r in held_out}
    assert 800 <= len(train) + len(held_out) <= 1500
    assert all(r["positive"] != r["negative"] for r in train + held_out)
