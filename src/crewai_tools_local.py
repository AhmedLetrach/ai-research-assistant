
import json
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr
from crewai.tools import BaseTool

from src.search import search_papers
from src.academic_search import search_academic_papers


class SearchPapersInput(BaseModel):
    """Arguments accepted by the local paper-search tool."""

    query: str = Field(
        ...,
        min_length=1,
        description="Research topic to search for in the local dataset.",
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of matching records to return.",
    )


class SearchAcademicPapersInput(BaseModel):
    """Arguments accepted by the academic paper-search tool."""

    topic: str = Field(
        ...,
        min_length=1,
        description="Research topic to search for in OpenAlex.",
    )


class SearchLocalPapersTool(BaseTool):
    name: str = "Search local research papers"
    description: str = (
        "Search the local papers.json dataset by title, abstract, "
        "research area, or keywords. Use this before making claims "
        "about which papers the dataset contains."
    )
    args_schema: type[BaseModel] = SearchPapersInput

    _evidence_store: list[dict[str, Any]] = PrivateAttr(
        default_factory=list
    )

    def __init__(
        self,
        evidence_store: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)

        if evidence_store is not None:
            self._evidence_store = evidence_store

    def _run(self, query: str, max_results: int = 5) -> str:
        if not query.strip():
            return json.dumps({"error": "Query must not be empty."})

        if type(max_results) is not int or not 1 <= max_results <= 10:
            return json.dumps({
                "error": "max_results must be an integer from 1 to 10."
            })

        results = search_papers(query, max_results=max_results)

        known_ids = {
            str(record["id"])
            for record in self._evidence_store
            if "id" in record
        }

        for record in results:
            record_id = (
                str(record["id"]) if "id" in record else None
            )

            if record_id is None or record_id not in known_ids:
                self._evidence_store.append(record)

                if record_id is not None:
                    known_ids.add(record_id)

        return json.dumps(results, ensure_ascii=False)


class SearchAcademicPapersTool(BaseTool):
    name: str = "search_academic_papers"
    description: str = (
        "Search OpenAlex for real academic publications. "
        "Input should be a research topic or query. "
        "Returns paper IDs, titles, authors, years, DOIs, "
        "abstracts when available, and source URLs."
    )
    args_schema: type[BaseModel] = SearchAcademicPapersInput

    _evidence_store: list[dict[str, Any]] = PrivateAttr(
        default_factory=list
    )

    def __init__(
        self,
        evidence_store: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)

        if evidence_store is not None:
            self._evidence_store = evidence_store

    def _run(self, topic: str) -> str:
        """Search OpenAlex and record the returned evidence."""

        if not topic.strip():
            return json.dumps({
                "error": "Research topic must not be empty."
            })

        try:
            papers = search_academic_papers(topic, limit=5)
        except (RuntimeError, ValueError) as exc:
            return json.dumps({
                "error": f"Academic search failed: {exc}"
            })

        if not papers:
            return json.dumps({
                "message": "No academic papers found for this topic."
            })

        known_ids = {
            str(record["id"])
            for record in self._evidence_store
            if "id" in record
        }

        for paper in papers:
            paper_id = str(paper["id"]) if "id" in paper else None

            if paper_id is None or paper_id not in known_ids:
                self._evidence_store.append(paper)

                if paper_id is not None:
                    known_ids.add(paper_id)

        return "\n\n".join(
            (
                f"ID: [{paper['id']}]\n"
                f"Title: {paper['title']}\n"
                f"Authors: {', '.join(paper['authors']) or 'Unknown'}\n"
                f"Year: {paper['year'] or 'Unknown'}\n"
                f"DOI: {paper['doi'] or 'Not available'}\n"
                f"URL: {paper['url'] or 'Not available'}\n"
                f"Abstract: {paper['abstract'] or 'Not available'}"
            )
            for paper in papers
        )
