from pathlib import Path

from maintidoc.config import Settings
from maintidoc.models import DocumentElement, ElementType
from maintidoc.vector_store import QdrantVectorStore, portable_path, resolve_stored_path


def element(page: int, image_path: Path) -> DocumentElement:
    return DocumentElement(
        document_id="doc",
        file_name="manuel.pdf",
        page=page,
        element_id=f"page_{page:03d}_image_001",
        element_type=ElementType.IMAGE,
        content="Photo du panneau",
        image_path=image_path,
    )


def test_index_stores_relative_paths_and_filters_on_page(tmp_path) -> None:
    config = Settings(data_dir=tmp_path, qdrant_path=tmp_path / "qdrant", image_embedding_size=2)
    images = [tmp_path / "extracted" / "doc" / f"{page}.png" for page in (1, 2)]
    for image in images:
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"png")
    store = QdrantVectorStore(config)
    store.replace_document(
        "doc", [], [], [element(1, images[0]), element(2, images[1])], [[1.0, 0.0], [0.0, 1.0]]
    )

    points, _ = store.client.scroll(config.image_collection, with_payload=True)
    assert {point.payload["image_path"] for point in points} == {
        "extracted/doc/1.png",
        "extracted/doc/2.png",
    }
    assert len(store.search_images([1.0, 0.0], 5)) == 2
    hits = store.search_images([1.0, 0.0], 5, [2])
    assert [hit.page for hit in hits] == [2]
    assert hits[0].image_path == str(images[1].resolve())
    assert store.search_images([1.0, 0.0], 5, [99]) == []


def test_old_absolute_path_is_found_after_project_move(tmp_path) -> None:
    image = tmp_path / "extracted" / "doc" / "1.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"png")
    old = "/ancien/emplacement/Maintidoc/data/extracted/doc/1.png"
    assert resolve_stored_path(old, tmp_path) == str(image.resolve())


def test_stored_path_cannot_leave_data_directory(tmp_path) -> None:
    assert resolve_stored_path("../../etc/passwd", tmp_path) is None
    assert resolve_stored_path(None, tmp_path) is None
    assert portable_path(tmp_path / "extracted" / "a.png", tmp_path) == "extracted/a.png"
