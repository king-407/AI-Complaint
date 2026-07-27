from datetime import UTC, datetime
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from langchain.tools import tool


# Identifies this application to websites instead of using a blank user agent.
USER_AGENT = "complaint-assistant-portfolio/0.1"


@tool
def search_web(query: str, max_results: int = 5) -> list[dict]:
    """Search the public web and return titles, URLs, and snippets."""

    # Clamp the result count to control tool latency and prompt size.
    results = DDGS().text(query, max_results=min(max(max_results, 1), 8))
    return [
        {
            "title": result.get("title", ""),
            "url": result.get("href", ""),
            "snippet": result.get("body", ""),
        }
        for result in results
    ]


@tool
def open_webpage(url: str) -> dict:
    """Retrieve a public webpage and return readable text with metadata."""

    # Reject local/file-style schemes before making a network request.
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Only HTTP and HTTPS URLs are allowed.")

    response = httpx.get(
        url,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=20,
    )
    response.raise_for_status()

    content_type = response.headers.get("content-type", "")
    if "text/html" not in content_type:
        raise ValueError("The selected source is not an HTML webpage.")

    # Remove code and styling that add noise but no policy meaning.
    soup = BeautifulSoup(response.text, "html.parser")
    for element in soup(["script", "style", "noscript", "svg"]):
        element.decompose()

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    text = " ".join(soup.get_text(" ", strip=True).split())

    return {
        "title": title,
        "url": str(response.url),
        "domain": urlparse(str(response.url)).netloc,
        # Bound the amount of webpage content returned to the agent.
        "text": text[:40_000],
        "retrieved_at": datetime.now(UTC).isoformat(),
    }
