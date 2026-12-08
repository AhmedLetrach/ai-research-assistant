from __future__ import annotations

import json
import math
from typing import Any, TYPE_CHECKING

from src.pdf_rag.lexical_retriever import LexicalRetriever
from src.pdf_rag.rank_fusion import reciprocal_rank_fusion

if TYPE_CHECKING:
    from src.pdf_rag.pipeline import PDFRAGPipeline


class MultiCollectionRetriever:
    """Search saved collections, optionally restricted to document groups."""

    def __init__(self, pipeline: PDFRAGPipeline):
        self.pipeline = pipeline
        self.lexical_retriever = LexicalRetriever()

    @staticmethod
    def _validate_inputs(query, top_k, min_score, retrieval_mode):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('query must be a non-empty string.')
        if type(top_k) is not int or top_k <= 0:
            raise ValueError('top_k must be a positive integer.')
        if retrieval_mode not in ('semantic', 'lexical', 'hybrid'):
            raise ValueError('Invalid retrieval mode.')
        if min_score is not None:
            if (not isinstance(min_score, (int, float)) or isinstance(min_score, bool)
                    or not math.isfinite(min_score) or not -1 <= min_score <= 1):
                raise ValueError('min_score must be between -1.0 and 1.0.')
            if retrieval_mode != 'semantic':
                raise ValueError('min_score is only supported for semantic retrieval.')

    @staticmethod
    def _selected(item, collection_id, selected_documents):
        return selected_documents is None or (collection_id, item.get('filename')) in selected_documents

    def _retrieve_semantic(self, query, collections, top_k, min_score=None, selected_documents=None):
        embedding = self.pipeline.embedding_model.embed_query(query)
        candidates = []
        for collection in collections:
            cid = collection['collection_id']
            store = self.pipeline.open_collection(cid).vector_store
            # Filter before final top-k. Exact flat search avoids losing selected hits.
            depth = top_k if selected_documents is None else store.size
            if depth == 0:
                continue
            for result in store.search(query_embedding=embedding, top_k=depth):
                if not self._selected(result, cid, selected_documents):
                    continue
                if min_score is not None and result['similarity_score'] < min_score:
                    continue
                candidates.append({**result, 'collection_id': cid, 'collection_name': collection['name']})
        candidates.sort(key=lambda item: item['similarity_score'], reverse=True)
        return candidates[:top_k]

    def _load_lexical_chunks(self, collections, selected_documents=None):
        chunks = []
        for collection in collections:
            cid = collection['collection_id']
            path = self.pipeline.collection_manager.collections_dir / cid / 'vector_store' / 'chunks.json'
            with path.open('r', encoding='utf-8') as file:
                metadata = json.load(file)
            if not isinstance(metadata['chunks'], list):
                raise ValueError('Invalid collection chunks.')
            for position, chunk in enumerate(metadata['chunks']):
                if not isinstance(chunk, dict) or not isinstance(chunk.get('text'), str) or not chunk['text'].strip():
                    raise ValueError('Invalid chunk in saved collection.')
                if self._selected(chunk, cid, selected_documents):
                    chunks.append({**chunk, 'chunk_position': position, 'collection_id': cid, 'collection_name': collection['name']})
        return chunks

    def _retrieve_lexical(self, query, collections, top_k, selected_documents=None):
        return self.lexical_retriever.retrieve(query=query, chunks=self._load_lexical_chunks(collections, selected_documents), top_k=top_k)

    def retrieve(self, query: str, top_k: int = 5, min_score: float | None = None,
                 retrieval_mode: str = 'semantic', selected_documents: list[tuple[str, str]] | None = None) -> list[dict[str, Any]]:
        self._validate_inputs(query, top_k, min_score, retrieval_mode)
        selected = None
        if selected_documents is not None:
            if not isinstance(selected_documents, (list, tuple)) or any(
                not isinstance(item, (list, tuple)) or len(item) != 2 or
                any(not isinstance(value, str) or not value.strip() for value in item)
                for item in selected_documents
            ):
                raise ValueError('Invalid document selection.')
            selected = {tuple(item) for item in selected_documents}
        collections = self.pipeline.collection_manager.list_collections()
        if selected is not None:
            ids = {cid for cid, _ in selected}
            collections = [c for c in collections if c['collection_id'] in ids]
        if not collections:
            self.lexical_retriever.clear()
            return []
        query = query.strip()
        if retrieval_mode == 'semantic':
            return self._retrieve_semantic(query, collections, top_k, min_score, selected)
        if retrieval_mode == 'lexical':
            return self._retrieve_lexical(query, collections, top_k, selected)
        depth = max(20, top_k * 3)
        lexical = self._retrieve_lexical(query, collections, depth, selected)
        semantic = self._retrieve_semantic(query, collections, depth, selected_documents=selected)
        return reciprocal_rank_fusion(rankings=[semantic, lexical], top_k=top_k)
