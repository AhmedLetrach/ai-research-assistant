from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence, TYPE_CHECKING

from src.pdf_rag.citations import validate_citations
from src.pdf_rag.chunker import chunk_document
from src.pdf_rag.collection_manager import CollectionManager
from src.pdf_rag.embeddings import LocalEmbeddingModel

if TYPE_CHECKING:
    from src.pdf_rag.vector_store import FaissVectorStore


def load_pdf(*args, **kwargs):
    from src.pdf_rag.pdf_loader import load_pdf as loader

    return loader(*args, **kwargs)


def PDFAnswerGenerator(*args, **kwargs):
    from src.pdf_rag.answer_generator import PDFAnswerGenerator as generator

    return generator(*args, **kwargs)


@dataclass
class PDFRAGSession:
    """An in-memory view of a temporary session or saved collection."""

    vector_store: FaissVectorStore
    session_type: str
    collection_id: str | None = None
    documents: list[dict[str, Any]] | None = None


class PDFRAGPipeline:
    """Coordinate local PDF processing, retrieval, and optional online answers."""

    def __init__(
        self,
        collection_manager: CollectionManager | None = None,
        embedding_model: Any | None = None,
        answer_generator_factory: Callable[[str], Any] | None = None,
        pdf_loader: Callable[[str | Path], dict[str, Any]] = load_pdf,
        chunker: Callable[..., list[dict[str, Any]]] = chunk_document,
    ):
        self.collection_manager = (
            collection_manager or CollectionManager()
        )
        self.embedding_model = embedding_model or LocalEmbeddingModel()
        self.answer_generator_factory = (
            answer_generator_factory or PDFAnswerGenerator
        )
        self.pdf_loader = pdf_loader
        self.chunker = chunker

    @staticmethod
    def _validate_pdf_paths(
        pdf_paths: Sequence[str | Path],
    ) -> list[Path]:
        if isinstance(pdf_paths, (str, Path)) or not pdf_paths:
            raise ValueError("Provide one or more PDF file paths.")

        paths = [Path(path).resolve() for path in pdf_paths]

        for path in paths:
            if not path.is_file():
                raise ValueError(f"PDF file does not exist: {path}")
            if path.suffix.lower() != ".pdf":
                raise ValueError(f"File is not a PDF: {path}")

        return paths

    def _prepare_documents(
        self,
        pdf_paths: Sequence[str | Path],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Extract and chunk PDFs locally, also calculating their file hashes."""
        paths = self._validate_pdf_paths(pdf_paths)

        documents = []
        all_chunks = []
        file_records = []
        seen_hashes = set()

        for path in paths:
            file_hash = self.collection_manager.calculate_file_hash(path)

            if file_hash in seen_hashes:
                raise ValueError(
                    f"Duplicate PDF supplied more than once: {path.name}"
                )
            seen_hashes.add(file_hash)

            document = self.pdf_loader(path)
            chunks = self.chunker(document)

            if not chunks:
                raise ValueError(
                    f"No text chunks were produced for {path.name}."
                )

            documents.append(document)
            all_chunks.extend(chunks)
            file_records.append(
                {
                    "filename": document["filename"],
                    "file_path": str(path),
                    "file_hash": file_hash,
                    "page_count": document["page_count"],
                    "chunk_count": len(chunks),
                }
            )

        return documents, all_chunks, file_records

    def _build_vector_store(
        self,
        chunks: list[dict[str, Any]],
    ) -> FaissVectorStore:
        """Create a local FAISS index from text chunks."""
        from src.pdf_rag.vector_store import FaissVectorStore
        if not chunks:
            raise ValueError("Cannot build an index without text chunks.")

        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedding_model.embed_texts(texts)

        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise ValueError(
                "The embedding model returned an invalid embedding array."
            )

        store = FaissVectorStore(dimension=embeddings.shape[1])
        store.add_chunks(chunks, embeddings)
        return store

    def create_temporary_session(
        self,
        pdf_paths: Sequence[str | Path],
    ) -> PDFRAGSession:
        """Index PDFs locally in memory without saving a collection."""
        _, chunks, _ = self._prepare_documents(pdf_paths)
        store = self._build_vector_store(chunks)

        return PDFRAGSession(
            vector_store=store,
            session_type="temporary",
            documents=[
                {
                    "filename": chunk["filename"],
                    "page_number": chunk["page_number"],
                }
                for chunk in chunks
            ],
        )

    def create_collection(
        self,
        name: str,
        pdf_paths: Sequence[str | Path],
    ) -> dict[str, Any]:
        """Create and persist a collection containing the supplied PDFs."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Collection name must be non-empty.")

        _, chunks, file_records = self._prepare_documents(pdf_paths)
        store = self._build_vector_store(chunks)

        metadata = self.collection_manager.create_collection(name)
        collection_id = metadata["collection_id"]

        try:
            collection_path = (
                self.collection_manager.collections_dir / collection_id
            )
            store.save(collection_path / "vector_store")

            for record in file_records:
                self.collection_manager.add_document_record(
                    collection_id,
                    **record,
                )
        except Exception:
            # Do not leave a partially created collection behind.
            import shutil

            shutil.rmtree(
                self.collection_manager.collections_dir / collection_id,
                ignore_errors=True,
            )
            raise

        return self.collection_manager.get_collection(collection_id)

    def add_pdfs_to_collection(
        self,
        collection_id: str,
        pdf_paths: Sequence[str | Path],
    ) -> dict[str, Any]:
        """Add PDFs to an existing collection and update its index."""
        from src.pdf_rag.vector_store import FaissVectorStore
        metadata = self.collection_manager.get_collection(collection_id)
        collection_path = (
            self.collection_manager.collections_dir / collection_id
        )
        store_path = collection_path / "vector_store"

        if store_path.exists():
            store = FaissVectorStore.load(store_path)
        else:
            store = None

        _, new_chunks, file_records = self._prepare_documents(pdf_paths)

        existing_hashes = {
            record["file_hash"] for record in metadata["documents"]
        }

        for record in file_records:
            if record["file_hash"] in existing_hashes:
                raise ValueError(
                    f"PDF already exists in collection: {record['filename']}"
                )

        embeddings = self.embedding_model.embed_texts(
            [chunk["text"] for chunk in new_chunks]
        )

        if store is None:
            store = FaissVectorStore(dimension=embeddings.shape[1])
        elif store.dimension != embeddings.shape[1]:
            raise ValueError(
                "Embedding dimension does not match the existing collection."
            )

        store.add_chunks(new_chunks, embeddings)

        # Save the updated index, then persist the associated document records.
        store.save(store_path)

        for record in file_records:
            self.collection_manager.add_document_record(
                collection_id,
                **record,
            )

        return self.collection_manager.get_collection(collection_id)

    def open_collection(self, collection_id: str) -> PDFRAGSession:
        """Load a saved collection index for querying."""
        from src.pdf_rag.vector_store import FaissVectorStore
        metadata = self.collection_manager.get_collection(collection_id)
        store_path = (
            self.collection_manager.collections_dir
            / collection_id
            / "vector_store"
        )
        store = FaissVectorStore.load(store_path)

        return PDFRAGSession(
            vector_store=store,
            session_type="persistent",
            collection_id=collection_id,
            documents=metadata["documents"],
        )

    def ask(
        self,
        session: PDFRAGSession,
        question: str,
        *,
        top_k: int = 5,
        min_score: float | None = None,
        answer_mode: str = "evidence",
        allow_remote: bool = False,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve evidence locally and optionally request an online answer."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        if answer_mode not in {"evidence", "online"}:
            raise ValueError("answer_mode must be 'evidence' or 'online'.")

        if answer_mode == "online":
            if not allow_remote:
                raise PermissionError(
                    "Remote generation is disabled. Set allow_remote=True "
                    "only when you consent to sending the question and "
                    "retrieved passages to the remote model."
                )
            if not model_id or not model_id.strip():
                raise ValueError(
                    "model_id is required for online answer generation."
                )
        from src.pdf_rag.retriever import PDFRetriever
        retriever = PDFRetriever(
            vector_store=session.vector_store,
            embedding_model=self.embedding_model,
        )
        evidence = retriever.retrieve(
            query=question.strip(),
            top_k=top_k,
            min_score=min_score,
        )

        if not evidence:
            return {
                "answer": (
                    "No relevant passages were retrieved. Try rephrasing "
                    "the question or checking the PDF's extracted text."
                ),
                "mode": answer_mode,
                "evidence": [],
                "citations": [],
                "warnings": ["No evidence was retrieved."],
            }

        if answer_mode == "evidence":
            citations = [
                {
                    "filename": item["filename"],
                    "page_number": item["page_number"],
                }
                for item in evidence
            ]

            return {
                "answer": (
                    "Offline evidence retrieval is complete. No generative "
                    "model was called. Review the retrieved passages below."
                ),
                "mode": "evidence",
                "evidence": evidence,
                "citations": citations,
                "warnings": [
                    "Offline mode currently retrieves evidence only; "
                    "local LLM answer generation is not implemented yet."
                ],
            }

        # Only the question and selected passages are passed to the generator.
        generator = self.answer_generator_factory(model_id)
        result = generator.generate_answer(
            question=question.strip(),
            evidence=evidence,
        )

        citation_check = validate_citations(
            result["answer"],
            evidence,
        )

        return {
            **result,
            "mode": "online",
            "citation_check": citation_check,
        }
