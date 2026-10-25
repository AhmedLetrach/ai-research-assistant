
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


OPENALEX_API_URL = "https://api.openalex.org/works"


def _reconstruct_abstract(inverted_index: dict | None) -> str:
    """Reconstruct an abstract from OpenAlex's inverted-index format."""
    if not inverted_index:
        return ""

    words = {}

    for word, positions in inverted_index.items():
        for position in positions:
            words[position] = word

    return " ".join(words[position] for position in sorted(words))


def search_academic_papers(
    topic: str,
    limit: int = 5,
) -> list[dict]:
    """Search OpenAlex and return normalized academic paper records."""
    if not topic.strip():
        raise ValueError("The research topic must not be empty.")

    if not 1 <= limit <= 25:
        raise ValueError("The limit must be between 1 and 25.")

    params = {
        "search": topic.strip(),
        "per_page": limit,
        "select": (
            "id,title,publication_year,doi,authorships,"
            "primary_location,open_access,abstract_inverted_index"
        ),
    }

    url = f"{OPENALEX_API_URL}?{urlencode(params)}"
    request = Request(
        url,
        headers={"User-Agent": "AIResearchAssistant/1.0"},
    )

    try:
        with urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(
            f"OpenAlex returned HTTP {exc.code}."
        ) from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(
            "Could not reach OpenAlex. Check your internet connection."
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "OpenAlex returned an invalid JSON response."
        ) from exc

    papers = []

    for item in payload.get("results", []):
        authors = [
            authorship.get("author", {}).get("display_name", "")
            for authorship in item.get("authorships", [])
        ]
        authors = [author for author in authors if author]

        doi = item.get("doi")
        location = item.get("primary_location") or {}
        landing_page = location.get("landing_page_url")
        openalex_id = item.get("id", "")

        papers.append(
            {
                "id": (
                    "OA-" + openalex_id.rstrip("/").split("/")[-1]
                    if openalex_id
                    else ""
                ),
                "title": item.get("title") or "Untitled",
                "authors": authors,
                "year": item.get("publication_year"),
                "doi": doi,
                "url": landing_page or doi or openalex_id,
                "abstract": _reconstruct_abstract(
                    item.get("abstract_inverted_index")
                ),
                "source": "OpenAlex",
                "is_open_access": (
                    item.get("open_access", {}).get("is_oa")
                ),
            }
        )

    return papers
