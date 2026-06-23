from crewai.tools import tool
from utils.logger import get_logger

logger = get_logger("tools.search")

@tool("Web Search Tool")
def web_search_tool(query: str) -> str:
    """
    Search the web for information about a given query.
    Returns top results with title, URL, and a short snippet.
    Use this to gather facts, statistics, and references.
    """
    logger.info(f"[SEARCH] {query}")
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=6))

        if not results:
            logger.warning(f"[SEARCH] No results for: {query}")
            return "No results found."

        lines = []
        for i, r in enumerate(results, 1):
            lines.append(
                f"[{i}] {r.get('title', 'No Title')}\n"
                f"    URL: {r.get('href', '')}\n"
                f"    {r.get('body', '')}\n"
            )

        logger.info(f"[SEARCH] {len(results)} results returned.")
        return "\n".join(lines)

    except Exception as e:
        logger.error(f"[SEARCH] Failed — {e}", exc_info=True)
        return f"Search failed: {e}"
