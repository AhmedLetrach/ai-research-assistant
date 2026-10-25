import json
from src.search import search_papers

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Research Assistant Search")



@mcp.tool()
def search_local_papers(query: str, max_results: int = 5) -> str:
    """Search the local research-paper dataset by topic."""

    if not query.strip():
        return json.dumps({"error": "Query must not be empty."})

    if type(max_results) is not int or not 1 <= max_results <= 10:
        return json.dumps({
            "error": "max_results must be an integer from 1 to 10."
        })

    results = search_papers(query, max_results=max_results)

    return json.dumps(
        {
            "query": query,
            "count": len(results),
            "papers": results,
        },
        ensure_ascii=False,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
