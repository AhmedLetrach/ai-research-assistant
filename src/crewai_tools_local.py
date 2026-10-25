
import json
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr
from crewai.tools import BaseTool

from src.search import search_papers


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
