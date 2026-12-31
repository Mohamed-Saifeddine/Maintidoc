import pytest
from conftest import make_info

from maintidoc.models import DocumentElement, ElementType
from maintidoc.storage import LocalFileStore, MetadataStore, portable_path
from maintidoc.vector_store import QdrantVectorStore


def element(document_id: str, page: int) -> DocumentElement:
    return DocumentElement(
        document_id=document_id,
        file_name=f"{document_id}.pdf",
        page=page,
        element_id=f"page_{page:03d}_image_001",
        element_type=ElementType.IMAGE,
        content="Photo du panneau",
    )


def fill(store: QdrantVectorStore, document_id: str, group: str) -> None:
    elements = [element(document_id, page) for page in (1, 2)]
    keys = {item.element_id: f"extracted/{document_id}/{item.page}.png" for item in elements}
    store.replace_document(
        make_info(document_id, [group]), [], [], elements, [[1.0, 0.0], [0.0, 1.0]], keys
    )


def test_group_filter_is_part_of_the_query(config) -> None:
    store = QdrantVectorStore(config)
    fill(store, "pompe", "equipe-pompes")
    fill(store, "convoyeur", "equipe-convoyeurs")
    hits = store.search_images([1.0, 0.0], 10, ["equipe-pompes"])
    assert {hit.document_id for hit in hits} == {"pompe"}
    assert store.search_images([1.0, 0.0], 10, ["autre"]) == []
    assert len(store.search_images([1.0, 0.0], 10, ["equipe-pompes", "equipe-convoyeurs"])) == 4


def test_page_filter_and_relative_paths(config) -> None:
    store = QdrantVectorStore(config)
    fill(store, "pompe", "equipe-pompes")
    hits = store.search_images([1.0, 0.0], 10, ["equipe-pompes"], [2])
    assert [hit.page for hit in hits] == [2]
    assert hits[0].image_path == "extracted/pompe/2.png"
    assert store.find_image("pompe", "page_001_image_001").page == 1
    assert store.find_image("pompe", "inconnu") is None


def test_local_files_survive_a_move_and_stay_in_data(tmp_path) -> None:
    image = tmp_path / "extracted" / "doc" / "1.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"png")
    store = LocalFileStore(tmp_path)
    assert portable_path(image, tmp_path) == "extracted/doc/1.png"
    assert store.read("extracted/doc/1.png") == b"png"
    assert store.read("/ancien/Maintidoc/data/extracted/doc/1.png") == b"png"
    with pytest.raises(PermissionError):
        store.read("../../etc/passwd")


def test_metadata_lists_only_allowed_documents_and_versions_index(config) -> None:
    metadata = MetadataStore(config.database_url)
    metadata.save_document(make_info("a", ["equipe-pompes"], sha256="1"))
    before = metadata.index_version(config)
    metadata.save_document(make_info("b", ["responsables"], sha256="2"))
    assert [d.document_id for d in metadata.list_documents(["equipe-pompes"])] == ["a"]
    assert metadata.index_version(config) != before
