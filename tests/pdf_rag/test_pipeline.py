
import numpy as np
import pytest

from src.pdf_rag.collection_manager import CollectionManager
from src.pdf_rag.pipeline import PDFRAGPipeline


class FakeEmbeddingModel:
    def embed_texts(self, texts):
        vectors = []

        for text in texts:
            value = sum(ord(char) for char in text) % 100
            vectors.append([float(value + 1), 1.0])

        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query):
        return self.embed_texts([query])[0]


class FakeAnswerGenerator:
    calls = []

    def __init__(self, model_id):
        self.model_id = model_id

    def generate_answer(self, question, evidence):
        self.calls.append(
            {
                "question": question,
                "evidence": evidence,
                "model_id": self.model_id,
            }
        )
        first = evidence[0]
        return {
            "answer": (
                f"Answer based on evidence "
                f"[{first['filename']}, p. {first['page_number']}]."
            ),
            "model_id": self.model_id,
            "citations": [],
            "warnings": [],
            "evidence": evidence,
        }


@pytest.fixture
def setup_pipeline(tmp_path):
    collections_dir = tmp_path / "collections"
    manager = CollectionManager(collections_dir=collections_dir)

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()

    first_pdf = pdf_dir / "first.pdf"
    second_pdf = pdf_dir / "second.pdf"
    first_pdf.write_bytes(b"fake pdf one")
    second_pdf.write_bytes(b"fake pdf two")

    def fake_loader(path):
        path = __import__("pathlib").Path(path)
        text = (
            "Neural networks and machine learning "
            if path.name == "first.pdf"
            else "Retrieval augmented generation and search "
        )
        return {
            "document_id": path.resolve().as_uri(),
            "filename": path.name,
            "file_path": str(path),
            "page_count": 1,
            "pages": [
                {
                    "page_number": 1,
                    "text": text,
                }
            ],
        }

    def fake_chunker(document):
        page = document["pages"][0]
        return [
            {
                "chunk_id": f"{document['filename']}-p1-c0",
                "document_id": document["document_id"],
                "filename": document["filename"],
                "page_number": page["page_number"],
                "chunk_index": 0,
                "text": page["text"],
            }
        ]

    FakeAnswerGenerator.calls = []

    pipeline = PDFRAGPipeline(
        collection_manager=manager,
        embedding_model=FakeEmbeddingModel(),
        answer_generator_factory=FakeAnswerGenerator,
        pdf_loader=fake_loader,
        chunker=fake_chunker,
    )

    return pipeline, first_pdf, second_pdf


def test_temporary_session_indexes_pdfs_in_memory(setup_pipeline):
    pipeline, first_pdf, _ = setup_pipeline

    session = pipeline.create_temporary_session([first_pdf])

    assert session.session_type == "temporary"
    assert session.collection_id is None
    assert session.vector_store.size == 1


def test_evidence_mode_does_not_call_remote_generator(setup_pipeline):
    pipeline, first_pdf, _ = setup_pipeline
    session = pipeline.create_temporary_session([first_pdf])

    result = pipeline.ask(session, "What does the paper discuss?")

    assert result["mode"] == "evidence"
    assert len(result["evidence"]) == 1
    assert FakeAnswerGenerator.calls == []


def test_online_mode_requires_explicit_permission(setup_pipeline):
    pipeline, first_pdf, _ = setup_pipeline
    session = pipeline.create_temporary_session([first_pdf])

    with pytest.raises(PermissionError):
        pipeline.ask(
            session,
            "What does the paper discuss?",
            answer_mode="online",
            model_id="test-model",
        )

    assert FakeAnswerGenerator.calls == []


def test_online_mode_sends_only_question_and_retrieved_evidence(setup_pipeline):
    pipeline, first_pdf, _ = setup_pipeline
    session = pipeline.create_temporary_session([first_pdf])

    result = pipeline.ask(
        session,
        "What does the paper discuss?",
        answer_mode="online",
        allow_remote=True,
        model_id="test-model",
    )

    assert result["mode"] == "online"
    assert len(FakeAnswerGenerator.calls) == 1
    call = FakeAnswerGenerator.calls[0]
    assert call["question"] == "What does the paper discuss?"
    assert len(call["evidence"]) == 1
    assert call["evidence"][0]["filename"] == "first.pdf"


def test_persistent_collection_can_be_reopened(setup_pipeline):
    pipeline, first_pdf, _ = setup_pipeline

    metadata = pipeline.create_collection("Research Papers", [first_pdf])
    session = pipeline.open_collection(metadata["collection_id"])

    assert session.session_type == "persistent"
    assert session.collection_id == metadata["collection_id"]
    assert session.vector_store.size == 1


def test_duplicate_pdf_is_rejected_in_collection(setup_pipeline):
    pipeline, first_pdf, _ = setup_pipeline

    metadata = pipeline.create_collection("Research Papers", [first_pdf])

    with pytest.raises(ValueError, match="already exists"):
        pipeline.add_pdfs_to_collection(
            metadata["collection_id"],
            [first_pdf],
        )


def test_adding_pdf_updates_persistent_index(setup_pipeline):
    pipeline, first_pdf, second_pdf = setup_pipeline

    metadata = pipeline.create_collection("Research Papers", [first_pdf])
    updated = pipeline.add_pdfs_to_collection(
        metadata["collection_id"],
        [second_pdf],
    )
    session = pipeline.open_collection(metadata["collection_id"])

    assert len(updated["documents"]) == 2
    assert session.vector_store.size == 2


def test_empty_question_is_rejected(setup_pipeline):
    pipeline, first_pdf, _ = setup_pipeline
    session = pipeline.create_temporary_session([first_pdf])

    with pytest.raises(ValueError, match="non-empty"):
        pipeline.ask(session, "   ")


def test_online_mode_requires_model_id(setup_pipeline):
    pipeline, first_pdf, _ = setup_pipeline
    session = pipeline.create_temporary_session([first_pdf])

    with pytest.raises(ValueError, match="model_id"):
        pipeline.ask(
            session,
            "Explain the paper.",
            answer_mode="online",
            allow_remote=True,
        )
