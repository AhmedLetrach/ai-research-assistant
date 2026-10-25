
import hashlib
import json

import pytest

from src.pdf_rag.collection_manager import CollectionManager


def test_create_collection(tmp_path):
    manager = CollectionManager(tmp_path / "collections")

    collection = manager.create_collection("My Research Papers")

    assert collection["name"] == "My Research Papers"
    assert collection["collection_id"] == "my-research-papers"
    assert collection["documents"] == []
    assert (tmp_path / "collections" / "my-research-papers" / "metadata.json").is_file()


def test_collection_name_must_not_be_empty(tmp_path):
    manager = CollectionManager(tmp_path / "collections")

    with pytest.raises(ValueError):
        manager.create_collection("   ")


def test_duplicate_names_get_unique_ids(tmp_path):
    manager = CollectionManager(tmp_path / "collections")

    first = manager.create_collection("Research")
    second = manager.create_collection("Research")

    assert first["collection_id"] == "research"
    assert second["collection_id"] == "research-2"


def test_list_collections_sorted_by_name(tmp_path):
    manager = CollectionManager(tmp_path / "collections")
    manager.create_collection("Zoology")
    manager.create_collection("Astronomy")

    collections = manager.list_collections()

    assert [item["name"] for item in collections] == ["Astronomy", "Zoology"]


def test_get_collection(tmp_path):
    manager = CollectionManager(tmp_path / "collections")
    created = manager.create_collection("Research")

    retrieved = manager.get_collection(created["collection_id"])

    assert retrieved == created


def test_get_missing_collection_raises_error(tmp_path):
    manager = CollectionManager(tmp_path / "collections")

    with pytest.raises(ValueError, match="does not exist"):
        manager.get_collection("missing")


def test_add_document_record(tmp_path):
    manager = CollectionManager(tmp_path / "collections")
    collection = manager.create_collection("Research")
    file_hash = hashlib.sha256(b"example pdf bytes").hexdigest()

    record = manager.add_document_record(
        collection["collection_id"],
        filename="paper.pdf",
        file_path="papers/paper.pdf",
        file_hash=file_hash,
        page_count=12,
        chunk_count=45,
    )

    assert record["filename"] == "paper.pdf"
    assert record["file_hash"] == file_hash
    assert record["page_count"] == 12
    assert record["chunk_count"] == 45

    updated = manager.get_collection(collection["collection_id"])
    assert len(updated["documents"]) == 1
    assert updated["documents"][0] == record


def test_duplicate_file_hash_is_rejected(tmp_path):
    manager = CollectionManager(tmp_path / "collections")
    collection = manager.create_collection("Research")
    file_hash = hashlib.sha256(b"same pdf").hexdigest()

    manager.add_document_record(
        collection["collection_id"],
        filename="paper.pdf",
        file_path="paper.pdf",
        file_hash=file_hash,
        page_count=2,
        chunk_count=3,
    )

    with pytest.raises(ValueError, match="already in the collection"):
        manager.add_document_record(
            collection["collection_id"],
            filename="renamed-paper.pdf",
            file_path="renamed-paper.pdf",
            file_hash=file_hash,
            page_count=2,
            chunk_count=3,
        )


def test_invalid_file_hash_is_rejected(tmp_path):
    manager = CollectionManager(tmp_path / "collections")
    collection = manager.create_collection("Research")

    with pytest.raises(ValueError, match="SHA-256"):
        manager.add_document_record(
            collection["collection_id"],
            filename="paper.pdf",
            file_path="paper.pdf",
            file_hash="not-a-valid-hash",
            page_count=2,
            chunk_count=3,
        )


def test_invalid_page_or_chunk_count_is_rejected(tmp_path):
    manager = CollectionManager(tmp_path / "collections")
    collection = manager.create_collection("Research")
    file_hash = hashlib.sha256(b"example").hexdigest()

    with pytest.raises(ValueError, match="must be positive"):
        manager.add_document_record(
            collection["collection_id"],
            filename="paper.pdf",
            file_path="paper.pdf",
            file_hash=file_hash,
            page_count=0,
            chunk_count=3,
        )


def test_calculate_file_hash(tmp_path):
    manager = CollectionManager(tmp_path / "collections")
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"example pdf bytes")

    expected = hashlib.sha256(b"example pdf bytes").hexdigest()

    assert manager.calculate_file_hash(pdf_path) == expected


def test_hash_missing_file_raises_error(tmp_path):
    manager = CollectionManager(tmp_path / "collections")

    with pytest.raises(ValueError, match="File does not exist"):
        manager.calculate_file_hash(tmp_path / "missing.pdf")


def test_list_collections_skips_invalid_metadata(tmp_path):
    manager = CollectionManager(tmp_path / "collections")
    broken_dir = tmp_path / "collections" / "broken"
    broken_dir.mkdir()
    (broken_dir / "metadata.json").write_text("{invalid json", encoding="utf-8")

    assert manager.list_collections() == []
