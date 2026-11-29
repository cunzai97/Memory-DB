"""Memory admin operations — backup, export, import, rebuild, purge. Not exposed to MCP."""

import json
import logging
from datetime import UTC, datetime
from typing import Any

from qdrant_client.http import models

from memory_simple.embedding import encode_batch as _encode_batch
from memory_simple.service import MemoryService, _payload_to_dict

logger = logging.getLogger(__name__)


class MemoryAdmin:
    """Admin operations for memory management. Uses MemoryService internally.

    Methods here are for CLI / scripts, not MCP tools.
    """

    def __init__(self, service: MemoryService | None = None):
        self.service = service or MemoryService()

    @property
    def client(self):
        return self.service.client

    @property
    def collection(self):
        return self.service.collection

    async def _ensure_collection(self) -> None:
        await self.service._ensure_collection()

    async def _scroll_all(self, batch_size: int = 100) -> list[Any]:
        """Scroll through all points in the collection using Qdrant cursor pagination."""
        all_points: list[Any] = []
        next_offset: Any = None

        while True:
            points, next_offset = await self.client.scroll(
                collection_name=self.collection,
                limit=batch_size,
                offset=next_offset,
                with_payload=True,
                with_vectors=False,
            )
            if not points:
                break
            all_points.extend(points)
            if next_offset is None:
                break

        return all_points

    async def list_memories(
        self,
        limit: int = 100,
        offset: Any = None,
    ) -> list[dict[str, Any]]:
        """List memories (no search). For admin/export use."""
        await self._ensure_collection()

        points, _ = await self.client.scroll(
            collection_name=self.collection,
            limit=limit,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        return [_payload_to_dict(point) for point in points]

    async def export_to_json(self, path: str) -> dict[str, Any]:
        """Export all memories as plain JSON. For backup."""
        await self._ensure_collection()
        all_points = await self._scroll_all(batch_size=100)
        all_memories = [_payload_to_dict(point) for point in all_points]

        export_data: dict[str, Any] = {
            "exported_at": datetime.now(UTC).isoformat(),
            "total_count": len(all_memories),
            "memories": all_memories,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)

        return {"path": path, "total_count": len(all_memories)}

    async def import_from_json(
        self,
        path: str,
        dedup_threshold: float = 0.85,
    ) -> dict[str, Any]:
        """Import memories from a JSON export file.

        Re-encodes all texts with the current embedding model.
        """
        await self._ensure_collection()
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return {"imported": 0, "error": "file_not_found", "path": path}
        except json.JSONDecodeError as e:
            return {"imported": 0, "error": f"invalid_json: {e}", "path": path}

        memories = data.get("memories", [])
        imported = 0
        skipped = 0
        deduped_count = 0

        if dedup_threshold == 0:
            valid_items = [m for m in memories if m.get("content")]
            skipped = len(memories) - len(valid_items)
            for i in range(0, len(valid_items), 32):
                batch = valid_items[i : i + 32]
                res = await self.service.store_memories_batch(batch)
                imported += res.get("stored", 0)
            return {
                "imported": imported,
                "skipped": skipped,
                "deduped": 0,
                "path": path,
            }

        for m in memories:
            content = m.get("content", "")
            if not content:
                skipped += 1
                continue
            tags = m.get("tags") or None
            result = await self.service.store_memory(
                content=content,
                tags=tags,
                dedup_threshold=dedup_threshold,
            )
            imported += 1
            if result.get("deduped"):
                deduped_count += 1

        return {
            "imported": imported,
            "skipped": skipped,
            "deduped": deduped_count,
            "path": path,
        }

    async def rebuild_index(
        self,
        new_embedding_url: str | None = None,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Re-encode all memories with the current (or a new) embedding model.

        Automatically recreates the collection if the new model's vector dimension differs.
        """
        await self._ensure_collection()
        url = new_embedding_url or self.service.embedding_url

        raw_points = await self._scroll_all(batch_size=100)
        all_points: list[tuple[str, dict[str, Any]]] = [
            (str(point.id), point.payload or {}) for point in raw_points
        ]

        total = len(all_points)
        rebuilt = 0
        errors = 0
        collection_recreated = False

        # Filter non-empty contents
        valid_points = [
            (pid, payload, payload.get("content", ""))
            for pid, payload in all_points
        ]
        non_empty = [(pid, payload, c) for pid, payload, c in valid_points if c]
        for pid, _, c in valid_points:
            if not c:
                logger.warning("Skipping empty content: %s", pid)

        for i in range(0, len(non_empty), batch_size):
            batch = non_empty[i : i + batch_size]
            texts = [c for _, _, c in batch]
            try:
                vectors = await _encode_batch(texts, url=url)
                if not vectors:
                    continue
                new_dim = len(vectors[0])

                # Recreate collection if vector dimension changed
                if (
                    not collection_recreated
                    and self.service.vector_size is not None
                    and new_dim != self.service.vector_size
                ):
                    logger.info(
                        "Vector dimension changed (%d -> %d); recreating collection '%s'",
                        self.service.vector_size,
                        new_dim,
                        self.collection,
                    )
                    await self.client.delete_collection(collection_name=self.collection)
                    await self.client.create_collection(
                        collection_name=self.collection,
                        vectors_config=models.VectorParams(
                            size=new_dim,
                            distance=models.Distance.COSINE,
                        ),
                    )
                    await self.service._ensure_payload_indexes()
                    self.service.vector_size = new_dim
                    collection_recreated = True

                qdrant_points = [
                    models.PointStruct(id=pid, vector=vec, payload=payload)
                    for (pid, payload, _), vec in zip(batch, vectors)
                ]
                await self.client.upsert(
                    collection_name=self.collection,
                    points=qdrant_points,
                )
                rebuilt += len(qdrant_points)
            except Exception as e:
                logger.error("Rebuild batch error: %s", e)
                errors += len(batch)

        if new_embedding_url and url != self.service.embedding_url:
            self.service.embedding_url = url
            logger.info("Updated embedding_url to %s", url)

        return {
            "total": total,
            "rebuilt": rebuilt,
            "errors": errors,
        }

    async def delete_all(self) -> dict[str, Any]:
        """Delete all memories. Destructive — no undo."""
        await self._ensure_collection()

        selector = models.FilterSelector(filter=models.Filter())

        await self.client.delete(
            collection_name=self.collection,
            points_selector=selector,
        )
        return {"deleted": True}

    async def purge_unused(
        self,
        min_recall_count: int | None = None,
        unused_days: int | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Purge unused memories based on recall stats.

        Args:
            min_recall_count: Only delete memories with recall_count <= this value.
            unused_days: Only delete memories not recalled in X days.
            dry_run: If True (default), only count what would be deleted.

        Returns:
            {"deleted": N, "dry_run": true/false, "criteria": {...}}
        """
        await self._ensure_collection()

        all_points = await self._scroll_all(batch_size=100)
        all_memories = [_payload_to_dict(point) for point in all_points]

        to_delete: list[str] = []
        now = datetime.now(UTC)

        for m in all_memories:
            if min_recall_count is not None:
                rc = m.get("recall_count", 0)
                if isinstance(rc, dict):  # handle old bad data
                    rc = 0
                if rc > min_recall_count:
                    continue

            if unused_days is not None:
                lra = m.get("last_recalled_at")
                if lra is not None:
                    try:
                        last_recalled = datetime.fromisoformat(lra.replace("Z", "+00:00"))
                        days_since_recall = (now - last_recalled).days
                        if days_since_recall < unused_days:
                            continue
                    except Exception:
                        pass
                else:
                    created = m.get("created_at")
                    if created:
                        try:
                            created_dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
                            days_since_created = (now - created_dt).days
                            if days_since_created < unused_days:
                                continue
                        except Exception:
                            pass

            to_delete.append(m["id"])

        criteria = {
            "min_recall_count": min_recall_count,
            "unused_days": unused_days,
        }

        if dry_run:
            return {
                "deleted": 0,
                "would_delete": len(to_delete),
                "dry_run": True,
                "criteria": criteria,
            }

        if to_delete:
            await self.client.delete(
                collection_name=self.collection,
                points_selector=models.PointIdsList(points=to_delete),
            )

        return {
            "deleted": len(to_delete),
            "dry_run": False,
            "criteria": criteria,
        }
