
import json
from pathlib import Path


# Locate the project root independently of the terminal's current folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "papers.json"


def load_papers() -> list[dict]:
    """Load paper records from the local JSON dataset."""
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        papers = json.load(file)

    if not isinstance(papers, list):
        raise ValueError("The paper dataset must contain a JSON list.")

    return papers


def search_papers(query: str, max_results: int = 5) -> list[dict]:
    """Search paper titles, abstracts, areas, and keywords."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("The search query must not be empty.")

    if max_results < 1:
        raise ValueError("max_results must be at least 1.")

    papers = load_papers()
    terms = query.casefold().split()
    results = []

    for paper in papers:
        searchable_text = " ".join([
            paper.get("title", ""),
            paper.get("abstract", ""),
            paper.get("research_area", ""),
            " ".join(paper.get("keywords", []))
        ]).casefold()

        if all(term in searchable_text for term in terms):
            results.append(paper)

        if len(results) >= max_results:
            break

    return results
