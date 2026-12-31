import hashlib
import json

from maintidoc.config import Settings


def test_corpus_matches_its_manifest() -> None:
    directory = Settings().corpus_dir
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    documents = manifest["documents"]
    assert 30 <= len(documents) <= 50
    assert {d["equipment_type"] for d in documents} == {"pompe", "convoyeur"}
    kinds = [d["kind"] for d in documents]
    assert kinds.count("scan") >= 3 and kinds.count("contradiction") >= 2
    assert kinds.count("injection") >= 2
    for document in documents:
        content = (directory / document["file_name"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == document["sha256"]
        assert document["groups"]


def test_same_signal_has_different_meanings() -> None:
    manifest = json.loads((Settings().corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    for signal in ("voyant orange fixe", "voyant rouge fixe"):
        for family in ("pompe", "convoyeur"):
            values = [
                fact["value"]
                for fact in manifest["facts"]
                if fact["subject"] == signal and fact["family"] == family
            ]
            assert len(values) == len(set(values)) == 5
