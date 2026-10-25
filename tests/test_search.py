
from src.search import search_papers


def test_search_finds_matching_paper():
    results = search_papers("code documentation")

    assert len(results) > 0
    assert all(
        "code documentation" in (
            paper["title"] + " " + paper["abstract"]
        ).casefold()
        or (
            "code documentation" in paper["research_area"].casefold()
        )
        or all(
            term in " ".join(paper["keywords"]).casefold()
            for term in ["code", "documentation"]
        )
        for paper in results
    )


def test_search_is_case_insensitive():
    lower = search_papers("retrieval")
    upper = search_papers("RETRIEVAL")

    assert [paper["id"] for paper in lower] == [
        paper["id"] for paper in upper
    ]


def test_search_returns_empty_list_for_no_match():
    results = search_papers("quantum astrophysics")

    assert results == []


def test_search_respects_max_results():
    results = search_papers("LLM", max_results=2)

    assert len(results) <= 2


def test_empty_query_is_rejected():
    try:
        search_papers("   ")
    except ValueError:
        pass
    else:
        raise AssertionError("An empty query should raise ValueError.")
