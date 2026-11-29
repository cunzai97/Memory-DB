"""Embedding client — calls OpenAI-compatible /v1/embeddings API."""

import asyncio
import os

import httpx

# Default: your llama.cpp embedding server on localhost:8081
EMBEDDING_API_URL = os.getenv("EMBEDDING_API_URL", "http://localhost:8081/v1/embeddings")

_clients: dict[int, httpx.AsyncClient] = {}


def _get_client() -> httpx.AsyncClient:
    """Return a shared AsyncClient bound to the current running event loop."""
    loop = asyncio.get_running_loop()
    loop_id = id(loop)
    client = _clients.get(loop_id)
    if client is None or client.is_closed:
        # trust_env=False: don't let system proxy env vars break localhost connections
        client = httpx.AsyncClient(timeout=30.0, trust_env=False)
        _clients[loop_id] = client
    return client


async def encode_batch(
    texts: list[str],
    url: str | None = None,
    max_retries: int = 2,
) -> list[list[float]]:
    """Encode a batch of strings into vectors via the embedding API."""
    if not texts:
        return []
    api_url = url or EMBEDDING_API_URL
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            client = _get_client()
            resp = await client.post(
                api_url,
                json={"input": texts, "model": ""},
            )
            resp.raise_for_status()
            data = resp.json()
            items = sorted(data["data"], key=lambda x: x.get("index", 0))
            return [item["embedding"] for item in items]
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            last_error = e
            if attempt < max_retries:
                continue  # retry on transient errors
            raise
        except Exception:
            raise  # non-transient errors should fail fast
    raise RuntimeError(f"Failed to encode after {max_retries + 1} attempts: {last_error}")


async def encode(text: str, url: str | None = None, max_retries: int = 2) -> list[float]:
    """Encode a single string into a vector via the local embedding API."""
    vectors = await encode_batch([text], url=url, max_retries=max_retries)
    return vectors[0]


async def health_check(url: str | None = None) -> tuple[bool, str]:
    """Check if embedding API is reachable. Returns (ok, message)."""
    api_url = url or EMBEDDING_API_URL
    try:
        async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
            resp = await client.post(
                api_url,
                json={"input": ["test"], "model": ""},
            )
            resp.raise_for_status()
            data = resp.json()
            dim = len(data["data"][0]["embedding"])
            return True, f"OK (dimension={dim})"
    except httpx.ConnectError as e:
        return False, f"Connection failed: {e}"
    except httpx.TimeoutException:
        return False, "Timeout (5s)"
    except Exception as e:
        return False, f"Error: {e}"
