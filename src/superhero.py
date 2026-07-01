import os
import httpx

SUPERHERO_BASE_URL = "https://superheroapi.com/api.php"


async def search_superhero(name: str) -> dict:
    """
    Search the Superhero API by character name and return the raw JSON response.

    Uses httpx async client — non-blocking, compatible with FastAPI async context.
    Token is read from environment (.env -> SUPERHERO_API_TOKEN).

    Returns the raw API JSON, e.g.:
        {
            "response": "success",
            "results-for": "batman",
            "results": [ {...}, {...} ]
        }
    or on a miss:
        {
            "response": "error",
            "error": "character with given name not found"
        }
    """
    token = os.getenv("SUPERHERO_API_TOKEN")
    if not token:
        raise RuntimeError("SUPERHERO_API_TOKEN not set in environment (.env)")

    url = f"{SUPERHERO_BASE_URL}/{token}/search/{name}"

    async with httpx.AsyncClient(timeout=10, follow_redirects=True) as client:
    # async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.json()