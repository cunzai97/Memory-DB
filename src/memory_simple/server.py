"""MCP server — 4 tools: store_memory, get_memories, update_memory, delete_memory."""

import argparse
import asyncio
import logging
from typing import Any

from mcp.server.fastmcp import FastMCP

from memory_simple.embedding import health_check
from memory_simple.service import MemoryService

logger = logging.getLogger(__name__)

# Initialize MCP server and service
mcp = FastMCP("memory-db")
service = MemoryService()


@mcp.tool()
async def store_memory(
    content: str,
    tags: list[str] | None = None,
    dedup_threshold: float = 0.85,
) -> dict[str, Any]:
    """Store a memory (auto-chunks long text). Dedup threshold ≥ 0.85 updates similar memory in-place; 0 disables. Returns: {id, deduped}."""
    try:
        return await service.store_memory(
            content=content,
            tags=tags,
            dedup_threshold=dedup_threshold,
        )
    except ValueError as e:
        return {
            "error": str(e),
            "hint": 'store_memory(content="text", tags=["tag"])',
        }
    except Exception as e:
        logger.error("store_memory failed: %s", e)
        return {"error": f"MEMORY_LAYER_DEGRADED: {e}"}


@mcp.tool()
async def get_memories(
    query: str,
    limit: int = 5,
    min_score: float = 0.5,
    tags: list[str] | None = None,
    days: int | None = None,
) -> list[dict[str, Any]]:
    """Hybrid semantic+keyword search with optional tags/days filters and recency reranking. Returns: [{id, content, score, ...}] or []."""
    try:
        return await service.get_memories(
            query=query,
            limit=limit,
            min_score=min_score,
            tags=tags,
            days=days,
        )
    except Exception as e:
        logger.error("get_memories failed: %s", e)
        return [{
            "error": f"MEMORY_LAYER_DEGRADED: {e}",
            "hint": 'get_memories(query="text", limit=5, min_score=0.5)',
        }]


@mcp.tool()
async def update_memory(
    memory_id: str,
    content: str | None = None,
    old_text: str | None = None,
    new_text: str | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Update a memory by ID. Supports full replace (content) or partial replace (old_text→new_text). Returns: {updated: true, id, changes}."""
    try:
        return await service.update_memory(
            memory_id=memory_id,
            content=content,
            old_text=old_text,
            new_text=new_text,
            tags=tags,
        )
    except ValueError as e:
        return {
            "error": str(e),
            "hint": 'update_memory(memory_id="uuid", old_text="match", new_text="replace")',
        }
    except Exception as e:
        logger.error("update_memory failed: %s", e)
        return {
            "error": f"MEMORY_LAYER_DEGRADED: {e}",
            "hint": 'update_memory(memory_id="uuid", old_text="match", new_text="replace")',
        }


@mcp.tool()
async def delete_memory(
    memory_id: str,
) -> dict[str, Any]:
    """Delete a memory by ID. Returns: {deleted: true, id} or {deleted: false, id, error}."""
    try:
        return await service.delete_memory(memory_id=memory_id)
    except Exception as e:
        logger.error("delete_memory failed: %s", e)
        return {
            "error": f"MEMORY_LAYER_DEGRADED: {e}",
            "hint": 'delete_memory(memory_id="uuid")',
        }


def main(transport: str = "stdio") -> None:
    logging.basicConfig(level=logging.INFO)

    async def check_health():
        ok, msg = await health_check(service.embedding_url)
        if ok:
            logger.info("Embedding API: %s", msg)
        else:
            logger.error("Embedding API check failed: %s", msg)
            logger.error("Server will start but operations will fail.")

    asyncio.run(check_health())

    logger.info("Starting Memory-DB MCP server (transport=%s)", transport)
    mcp.run(transport=transport)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Memory-DB MCP server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse"],
        default="stdio",
        help="Transport protocol (default: stdio)",
    )
    args = parser.parse_args()
    main(transport=args.transport)
