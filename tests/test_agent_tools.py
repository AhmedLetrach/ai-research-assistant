
import json

from src import agent


def test_search_tool_returns_json_results(monkeypatch):
    """A valid request should call the search function."""
    expected = [{"id": "P1", "title": "Example paper"}]
    calls = []

    def fake_search(query, max_results=5):
        calls.append((query, max_results))
        return expected

    monkeypatch.setattr(agent, "search_papers", fake_search)

    result = agent.execute_tool(
        "search_papers",
        json.dumps({"query": "code documentation", "max_results": 3}),
    )

    assert json.loads(result) == expected
    assert calls == [("code documentation", 3)]


def test_unknown_tool_is_rejected():
    result = agent.execute_tool("delete_files", "{}")

    assert json.loads(result) == {"error": "Unknown tool."}


def test_invalid_json_is_rejected():
    result = agent.execute_tool("search_papers", "{not valid JSON")

    assert "error" in json.loads(result)


def test_empty_query_is_rejected():
    result = agent.execute_tool(
        "search_papers",
        json.dumps({"query": "   "}),
    )

    assert "error" in json.loads(result)


def test_unexpected_argument_is_rejected():
    result = agent.execute_tool(
        "search_papers",
        json.dumps({
            "query": "RAG",
            "delete_everything": True,
        }),
    )

    assert "error" in json.loads(result)


def test_max_results_is_limited():
    result = agent.execute_tool(
        "search_papers",
        json.dumps({
            "query": "RAG",
            "max_results": 1000,
        }),
    )

    assert "error" in json.loads(result)
