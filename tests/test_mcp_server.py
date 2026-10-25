
import asyncio
import json

from mcp.shared.memory import create_connected_server_and_client_session

from src import mcp_server


def test_mcp_client_can_discover_and_call_search(monkeypatch):
    def fake_search(query, max_results=5):
        return [{"id": "P1", "title": "Example paper"}]

    monkeypatch.setattr(mcp_server, "search_papers", fake_search)

    async def exercise_client():
        async with create_connected_server_and_client_session(
            mcp_server.mcp._mcp_server
        ) as session:
            tools = await session.list_tools()

            assert any(
                tool.name == "search_local_papers"
                for tool in tools.tools
            )

            result = await session.call_tool(
                "search_local_papers",
                {"query": "RAG", "max_results": 2},
            )

            payload = json.loads(result.content[0].text)

            assert payload["count"] == 1
            assert payload["papers"][0]["id"] == "P1"

    asyncio.run(exercise_client())
