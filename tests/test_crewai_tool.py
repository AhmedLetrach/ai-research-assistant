
import json

import pytest
from pydantic import ValidationError

from src import crewai_tools_local
from src.crewai_tools_local import SearchLocalPapersTool


def test_crewai_tool_returns_local_search_results(monkeypatch):
    expected = [{"id": "P1", "title": "Example paper"}]
    calls = []

    def fake_search(query, max_results=5):
        calls.append((query, max_results))
        return expected

    monkeypatch.setattr(
        crewai_tools_local,
        "search_papers",
        fake_search,
    )

    tool = crewai_tools_local.SearchLocalPapersTool()
    result = tool._run("RAG", max_results=3)

    assert json.loads(result) == expected
    assert calls == [("RAG", 3)]


def test_crewai_tool_rejects_blank_query():
    tool = crewai_tools_local.SearchLocalPapersTool()

    result = tool._run("   ")

    assert "error" in json.loads(result)


def test_crewai_tool_limits_max_results():
    tool = crewai_tools_local.SearchLocalPapersTool()

    with pytest.raises(ValidationError):
        tool.args_schema.model_validate({
            "query": "RAG",
            "max_results": 100,
        })


def test_search_tool_records_retrieved_evidence(monkeypatch):
    from src import crewai_tools_local

    expected = [
        {"id": "P1", "title": "Example paper"}
    ]

    monkeypatch.setattr(
        crewai_tools_local,
        "search_papers",
        lambda query, max_results=5: expected,
    )

    evidence_store = []
    tool = SearchLocalPapersTool(evidence_store=evidence_store)

    tool._run("RAG")

    assert evidence_store == expected


def test_search_tool_accumulates_multiple_search_calls(monkeypatch):
    from src import crewai_tools_local

    def fake_search(query, max_results=5):
        if query == "RAG":
            return [{"id": "P1", "title": "RAG paper"}]
        return [{"id": "P2", "title": "Code paper"}]

    monkeypatch.setattr(
        crewai_tools_local,
        "search_papers",
        fake_search,
    )

    evidence_store = []
    tool = SearchLocalPapersTool(evidence_store=evidence_store)

    tool._run("RAG")
    tool._run("code")

    assert [record["id"] for record in evidence_store] == ["P1", "P2"]


def test_search_tool_does_not_duplicate_evidence_ids(monkeypatch):
    from src import crewai_tools_local

    monkeypatch.setattr(
        crewai_tools_local,
        "search_papers",
        lambda query, max_results=5: [
            {"id": "P1", "title": "Example paper"}
        ],
    )

    evidence_store = []
    tool = SearchLocalPapersTool(evidence_store=evidence_store)

    tool._run("RAG")
    tool._run("retrieval")

    assert len(evidence_store) == 1
    assert evidence_store[0]["id"] == "P1"


from src.crewai_tools_local import SearchAcademicPapersTool


def test_academic_search_records_evidence(monkeypatch):
    from src import crewai_tools_local

    fake_papers = [
        {
            "id": "OA-W123",
            "title": "Example Code Documentation Study",
            "authors": ["Jane Doe"],
            "year": 2025,
            "doi": "https://doi.org/10.1234/example",
            "url": "https://example.org/paper",
            "abstract": "An example abstract.",
            "source": "OpenAlex",
            "is_open_access": True,
        }
    ]

    monkeypatch.setattr(
        crewai_tools_local,
        "search_academic_papers",
        lambda topic, limit=5: fake_papers,
    )

    evidence_store = []
    tool = SearchAcademicPapersTool()
    tool._evidence_store = evidence_store

    result = tool._run("code documentation")

    assert "OA-W123" in result
    assert "Example Code Documentation Study" in result
    assert evidence_store == fake_papers
