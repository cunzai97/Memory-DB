"""Memory service — core operations for MCP tools: store, get, update, delete."""

import asyncio
import logging
import math
import os
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models

from memory_simple.embedding import encode as _encode
from memory_simple.embedding import encode_batch as _encode_batch

logger = logging.getLogger(__name__)

DEFAULT_MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "1500"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))


def _payload_to_dict(
    point: Any,
    include_score: bool = False,
    score_override: float | None = None,
) -> dict[str, Any]:
    """Convert a Qdrant point to a plain dict."""
    payload = point.payload or {}
    result: dict[str, Any] = {
        "id": str(point.id),
        "content": payload.get("content", ""),
        "created_at": payload.get("created_at"),
        "tags": payload.get("tags"),
        "recall_count": payload.get("recall_count", 0),
        "last_recalled_at": payload.get("last_recalled_at"),
    }
    if payload.get("updated_at") is not None:
        result["updated_at"] = payload["updated_at"]
    if payload.get("group_id") is not None:
        result["group_id"] = payload["group_id"]
        result["chunk_index"] = payload.get("chunk_index")
        result["chunk_total"] = payload.get("chunk_total")
    if include_score:
        result["score"] = score_override if score_override is not None else point.score
    return result


def _chunk_text(
    text: str,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split long text into overlapping chunks along natural boundaries."""
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)
    separators = ("\n\n", "\n", "。", ". ", "! ", "? ", "；", "; ", " ")

    while start < text_len:
        end = min(start + max_chars, text_len)
        if end < text_len:
            best_split = -1
            min_split = start + max(max_chars // 2, 1)
            for sep in separators:
                pos = text.rfind(sep, min_split, end)
                if pos != -1:
                    best_split = pos + len(sep)
                    break
            if best_split != -1:
                end = best_split

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        next_start = end - overlap
        start = next_start if next_start > start else end

    return chunks or [text]


def _build_filter(
    tags: list[str] | None = None,
    days: int | None = None,
    text_query: str | None = None,
) -> models.Filter | None:
    """Build a Qdrant Filter from optional tags, recency days, and text match."""
    must: list[models.Condition] = []
    if tags:
        must.append(
            models.FieldCondition(
                key="tags",
                match=models.MatchAny(any=tags),
            )
        )
    if days is not None and days > 0:
        cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat()
        must.append(
            models.FieldCondition(
                key="created_at",
                range=models.DatetimeRange(gte=cutoff),
            )
        )
    if text_query:
        must.append(
            models.FieldCondition(
                key="content",
                match=models.MatchText(text=text_query),
            )
        )
    if not must:
        return None
    return models.Filter(must=must)


def _compute_rerank_score(
    point: Any,
    base_score: float,
    now: datetime,
    kw_boost: float = 0.0,
) -> float:
    """Combine semantic similarity with recency decay, recall frequency, and keyword boost."""
    payload = point.payload or {}
    ts_str = payload.get("updated_at") or payload.get("created_at")
    recency_score = 0.5
    if isinstance(ts_str, str) and ts_str:
        try:
            ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            age_days = max((now - ts).total_seconds() / 86400.0, 0.0)
            recency_score = math.exp(-0.03 * age_days)
        except Exception:
            pass

    rc = payload.get("recall_count", 0)
    if not isinstance(rc, (int, float)):
        rc = 0
    recall_boost = min(math.log1p(max(rc, 0)) / 5.0, 1.0)

    return 0.85 * base_score + 0.10 * recency_score + 0.05 * recall_boost + kw_boost


class MemoryService:
    """Memory service backed by Qdrant. Embeddings via local API.

    Core methods only — store, get, update, delete. For admin operations, use MemoryAdmin.
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        collection: str = "memory_embeddings",
        vector_size: int | None = None,
        embedding_url: str | None = None,
        max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        self.host = host or os.getenv("QDRANT_HOST", "localhost")
        self.port = port or int(os.getenv("QDRANT_PORT", "6333"))
        self.collection = collection
        env_dim = os.getenv("EMBEDDING_DIM")
        self.vector_size: int | None = vector_size or (int(env_dim) if env_dim else None)
        self.embedding_url = embedding_url
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap = chunk_overlap
        # trust_env=False: don't let system proxy env vars break localhost connections
        self.client = AsyncQdrantClient(
            host=self.host,
            port=self.port,
            trust_env=False,
            check_compatibility=False,
        )
        self._initialized = False
        self._init_lock = asyncio.Lock()

    async def _encode_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode 1 or more texts, using _encode for single items to preserve compatibility."""
        if not texts:
            return []
        if len(texts) == 1:
            return [await _encode(texts[0], url=self.embedding_url)]
        return await _encode_batch(texts, url=self.embedding_url)

    async def _ensure_payload_indexes(self) -> None:
        """Create payload indexes for tags, created_at, and content full-text search."""
        index_specs: list[tuple[str, Any]] = [
            ("tags", models.PayloadSchemaType.KEYWORD),
            ("group_id", models.PayloadSchemaType.KEYWORD),
            ("created_at", models.PayloadSchemaType.DATETIME),
            (
                "content",
                models.TextIndexParams(
                    type=models.TextIndexType.TEXT,
                    tokenizer=models.TokenizerType.MULTILINGUAL,
                    min_token_len=2,
                    max_token_len=20,
                ),
            ),
        ]
        for field_name, schema in index_specs:
            try:
                await self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field_name,
                    field_schema=schema,
                )
            except Exception as e:
                logger.debug("Skipping payload index for %s: %s", field_name, e)

    async def _ensure_collection(self, vector_size: int | None = None) -> None:
        if self._initialized:
            return
        async with self._init_lock:  # prevent race on concurrent calls
            if self._initialized:  # double-check after lock
                return
            try:
                collections = await self.client.get_collections()
                exists = any(c.name == self.collection for c in collections.collections)
                if not exists:
                    dim = vector_size or self.vector_size
                    if dim is None:
                        sample = await _encode("init", url=self.embedding_url)
                        dim = len(sample)
                    self.vector_size = dim
                    logger.info(
                        "Creating Qdrant collection '%s' (size %d)",
                        self.collection,
                        dim,
                    )
                    await self.client.create_collection(
                        collection_name=self.collection,
                        vectors_config=models.VectorParams(
                            size=dim,
                            distance=models.Distance.COSINE,
                        ),
                    )
                    await self._ensure_payload_indexes()
                elif vector_size is not None and self.vector_size is None:
                    self.vector_size = vector_size
                self._initialized = True
            except Exception as e:
                logger.error("Failed to initialize Qdrant: %s", e)
                raise

    async def store_memory(
        self,
        content: str,
        tags: list[str] | None = None,
        dedup_threshold: float = 0.85,
        auto_chunk: bool = True,
    ) -> dict[str, Any]:
        """Store a memory. Returns its ID.

        If dedup_threshold > 0, checks for semantically duplicate memories first.
        A match ≥ threshold updates the existing memory in-place (preserving recall stats
        and merging tags). Long content is automatically chunked when auto_chunk=True.
        """
        content = content.strip()
        if not content:
            raise ValueError("content must be non-empty")

        chunks = (
            _chunk_text(content, self.max_chunk_chars, self.chunk_overlap)
            if auto_chunk
            else [content]
        )

        # Multi-chunk path for long text
        if len(chunks) > 1:
            vectors = await self._encode_texts(chunks)
            await self._ensure_collection(vector_size=len(vectors[0]))
            group_id = str(uuid.uuid4())
            now_iso = datetime.now(UTC).isoformat()
            points: list[models.PointStruct] = []
            for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
                chunk_id = str(uuid.uuid4())
                payload: dict[str, Any] = {
                    "id": chunk_id,
                    "content": chunk,
                    "created_at": now_iso,
                    "recall_count": 0,
                    "last_recalled_at": None,
                    "group_id": group_id,
                    "chunk_index": idx,
                    "chunk_total": len(chunks),
                }
                if tags is not None:
                    payload["tags"] = tags
                points.append(models.PointStruct(id=chunk_id, vector=vector, payload=payload))

            await self.client.upsert(collection_name=self.collection, points=points)
            return {"id": group_id, "deduped": False, "chunks": len(chunks)}

        # Single-chunk path
        vector = (await self._encode_texts([content]))[0]
        await self._ensure_collection(vector_size=len(vector))
        now_iso = datetime.now(UTC).isoformat()

        # Smart dedup: search for near-duplicates and update in-place to preserve stats
        if dedup_threshold > 0:
            dup_results = await self.client.query_points(
                collection_name=self.collection,
                query=vector,
                limit=1,
                with_payload=True,
                with_vectors=False,
            )
            if dup_results.points and dup_results.points[0].score >= dedup_threshold:
                old_point = dup_results.points[0]
                old_id = str(old_point.id)
                old_payload = old_point.payload or {}
                merged_payload: dict[str, Any] = {
                    "id": old_id,
                    "content": content,
                    "created_at": old_payload.get("created_at") or now_iso,
                    "updated_at": now_iso,
                    "recall_count": old_payload.get("recall_count", 0),
                    "last_recalled_at": old_payload.get("last_recalled_at"),
                }
                old_tags = old_payload.get("tags") or []
                if tags is not None or old_tags:
                    merged_tags = sorted(set(old_tags) | set(tags or []))
                    if merged_tags:
                        merged_payload["tags"] = merged_tags

                await self.client.upsert(
                    collection_name=self.collection,
                    points=[models.PointStruct(id=old_id, vector=vector, payload=merged_payload)],
                )
                logger.info(
                    "Dedup: updated %s in-place (score=%.4f)",
                    old_id,
                    old_point.score,
                )
                return {"id": old_id, "deduped": True, "replaced_id": old_id}

        entity_id = str(uuid.uuid4())
        payload = {
            "id": entity_id,
            "content": content,
            "created_at": now_iso,
            "recall_count": 0,
            "last_recalled_at": None,
        }
        if tags is not None:
            payload["tags"] = tags

        await self.client.upsert(
            collection_name=self.collection,
            points=[models.PointStruct(id=entity_id, vector=vector, payload=payload)],
        )
        return {"id": entity_id, "deduped": False}

    async def store_memories_batch(
        self,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Batch store memories without per-item dedup (for fast imports)."""
        valid_items = [
            (item["content"].strip(), item.get("tags"))
            for item in items
            if isinstance(item.get("content"), str) and item["content"].strip()
        ]
        if not valid_items:
            return {"stored": 0, "ids": []}

        texts = [c for c, _ in valid_items]
        vectors = await self._encode_texts(texts)
        await self._ensure_collection(vector_size=len(vectors[0]))

        now_iso = datetime.now(UTC).isoformat()
        points: list[models.PointStruct] = []
        ids: list[str] = []
        for (content, tags), vector in zip(valid_items, vectors):
            entity_id = str(uuid.uuid4())
            payload: dict[str, Any] = {
                "id": entity_id,
                "content": content,
                "created_at": now_iso,
                "recall_count": 0,
                "last_recalled_at": None,
            }
            if tags is not None:
                payload["tags"] = tags
            points.append(models.PointStruct(id=entity_id, vector=vector, payload=payload))
            ids.append(entity_id)

        await self.client.upsert(collection_name=self.collection, points=points)
        return {"stored": len(points), "ids": ids}

    async def get_memories(
        self,
        query: str,
        limit: int = 5,
        min_score: float = 0.5,
        tags: list[str] | None = None,
        days: int | None = None,
        hybrid: bool = True,
    ) -> list[dict[str, Any]]:
        """Search memories by semantic similarity + optional hybrid keyword & metadata filters.

        Args:
            query: Search text (encoded via embedding API).
            limit: Maximum results to return (default 5).
            min_score: Minimum cosine similarity threshold (0.0–1.0).
            tags: Optional list of tags to filter by (MatchAny).
            days: Optional recency filter — only return memories created in the last N days.
            hybrid: Combine vector similarity with keyword MatchText RRF boost (default True).
        """
        vector = (await self._encode_texts([query]))[0]
        await self._ensure_collection(vector_size=len(vector))

        qdrant_filter = _build_filter(tags=tags, days=days)
        candidate_limit = max(limit * 3, limit)

        query_kwargs: dict[str, Any] = {
            "collection_name": self.collection,
            "query": vector,
            "limit": candidate_limit,
            "score_threshold": min_score,
            "with_payload": True,
            "with_vectors": False,
        }
        if qdrant_filter is not None:
            query_kwargs["query_filter"] = qdrant_filter

        results = await self.client.query_points(**query_kwargs)
        vector_points = [p for p in results.points if p.score >= min_score]

        # Optional hybrid keyword recall via Qdrant MatchText
        kw_ranks: dict[str, int] = {}
        kw_points_by_id: dict[str, Any] = {}
        if hybrid and query.strip():
            try:
                text_filter = _build_filter(tags=tags, days=days, text_query=query.strip())
                scroll_res = await self.client.scroll(
                    collection_name=self.collection,
                    scroll_filter=text_filter,
                    limit=candidate_limit,
                    with_payload=True,
                    with_vectors=False,
                )
                kw_points = scroll_res[0] if isinstance(scroll_res, tuple) else scroll_res
                for rank, kp in enumerate(kw_points):
                    pid = str(kp.id)
                    kw_ranks[pid] = rank
                    kw_points_by_id[pid] = kp
            except Exception as e:
                logger.debug("Hybrid text scroll skipped: %s", e)

        # Merge candidates and compute rerank score
        now = datetime.now(UTC)
        candidates: list[tuple[float, float | None, Any]] = []
        seen_ids: set[str] = set()

        for rank, point in enumerate(vector_points):
            pid = str(point.id)
            seen_ids.add(pid)
            kw_boost = 0.0
            if pid in kw_ranks:
                kw_boost = 1.0 / (60 + kw_ranks[pid]) + 0.05
            rerank = _compute_rerank_score(point, point.score, now, kw_boost=kw_boost)
            candidates.append((rerank, None, point))

        for pid, kp in kw_points_by_id.items():
            if pid in seen_ids:
                continue
            # Pure keyword hit (e.g. exact error code/identifier missed by vector threshold)
            kw_boost = 1.0 / (60 + kw_ranks[pid]) + 0.08
            synthetic_base = max(min_score, 0.5)
            rerank = _compute_rerank_score(kp, synthetic_base, now, kw_boost=kw_boost)
            candidates.append((rerank, round(min(synthetic_base + kw_boost, 0.99), 4), kp))

        if not candidates:
            return []

        # Sort by rerank score descending, then deduplicate chunks by group_id
        candidates.sort(key=lambda item: item[0], reverse=True)
        final_items: list[tuple[float | None, Any]] = []
        seen_groups: set[str] = set()

        for _, score_override, point in candidates:
            payload = point.payload or {}
            gid = payload.get("group_id")
            if gid:
                if gid in seen_groups:
                    continue
                seen_groups.add(gid)
            final_items.append((score_override, point))
            if len(final_items) >= limit:
                break

        # Update recall stats concurrently ONLY for the actually returned hits
        now_iso = now.isoformat()
        update_tasks = []
        for _, point in final_items:
            payload = point.payload or {}
            current_count = int(payload.get("recall_count", 0) or 0)
            update_tasks.append(
                self.client.set_payload(
                    collection_name=self.collection,
                    payload={
                        "recall_count": current_count + 1,
                        "last_recalled_at": now_iso,
                    },
                    points=[str(point.id)],
                )
            )
        if update_tasks:
            try:
                await asyncio.gather(*update_tasks)
            except Exception as e:
                logger.warning("Failed to update recall stats: %s", e)

        return [
            _payload_to_dict(point, include_score=True, score_override=score_override)
            for score_override, point in final_items
        ]

    @staticmethod
    def _group_filter(group_id: str) -> models.Filter:
        return models.Filter(
            must=[models.FieldCondition(key="group_id", match=models.MatchValue(value=group_id))]
        )

    async def _get_group_points(self, group_id: str) -> list[Any]:
        """Fetch all chunk points belonging to a group_id, sorted by chunk_index."""
        try:
            scroll_res = await self.client.scroll(
                collection_name=self.collection,
                scroll_filter=self._group_filter(group_id),
                limit=256,
                with_payload=True,
                with_vectors=False,
            )
            pts = scroll_res[0] if isinstance(scroll_res, tuple) else scroll_res
            return sorted(pts, key=lambda p: (p.payload or {}).get("chunk_index", 0))
        except Exception:
            return []

    async def _resolve_memory(self, memory_id: str) -> tuple[str | None, list[Any]]:
        """Resolve a memory_id (either point ID or group_id) to (group_id, points)."""
        try:
            retrieved = await self.client.retrieve(
                collection_name=self.collection,
                ids=[memory_id],
            )
        except Exception:
            retrieved = []

        if retrieved:
            pt = retrieved[0]
            gid = (pt.payload or {}).get("group_id")
            if gid:
                group_pts = await self._get_group_points(gid)
                return gid, (group_pts if group_pts else [pt])
            return None, [pt]

        group_pts = await self._get_group_points(memory_id)
        if group_pts:
            return memory_id, group_pts

        return None, []

    async def update_memory(
        self,
        memory_id: str,
        content: str | None = None,
        old_text: str | None = None,
        new_text: str | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Update a memory by ID (supports both single-point ID and chunked group_id)."""
        await self._ensure_collection()

        group_id, points = await self._resolve_memory(memory_id)
        if not points:
            return {"updated": False, "id": memory_id, "error": "not_found"}

        if content is None and tags is None and old_text is None and new_text is None:
            return {"updated": False, "id": memory_id, "error": "no_fields_provided"}

        if content is not None and (old_text is not None or new_text is not None):
            return {"updated": False, "id": memory_id, "error": "conflict"}

        if (old_text is not None and new_text is None) or (new_text is not None and old_text is None):
            return {"updated": False, "id": memory_id, "error": "incomplete_partial_replace"}

        now_iso = datetime.now(UTC).isoformat()
        if content is not None:
            content = content.strip()
            if not content:
                raise ValueError("content must be non-empty")

        content_changed = False

        # ── Grouped (multi-chunk) memory path ──────────────────────────
        if group_id is not None:
            if content is not None:
                # Full replace: preserve metadata, delete old chunks, re-store new chunks
                first_payload = points[0].payload or {}
                created_at = first_payload.get("created_at") or now_iso
                recall_count = max(int((p.payload or {}).get("recall_count", 0) or 0) for p in points)
                last_recalled = first_payload.get("last_recalled_at")
                final_tags = tags if tags is not None else first_payload.get("tags")

                new_chunks = _chunk_text(content, self.max_chunk_chars, self.chunk_overlap)
                vectors = await self._encode_texts(new_chunks)

                await self.client.delete(
                    collection_name=self.collection,
                    points_selector=models.FilterSelector(filter=self._group_filter(group_id)),
                )

                new_points: list[models.PointStruct] = []
                if len(new_chunks) > 1:
                    for idx, (chunk, vec) in enumerate(zip(new_chunks, vectors)):
                        cid = str(uuid.uuid4())
                        pl: dict[str, Any] = {
                            "id": cid,
                            "content": chunk,
                            "created_at": created_at,
                            "updated_at": now_iso,
                            "recall_count": recall_count,
                            "last_recalled_at": last_recalled,
                            "group_id": group_id,
                            "chunk_index": idx,
                            "chunk_total": len(new_chunks),
                        }
                        if final_tags is not None:
                            pl["tags"] = final_tags
                        new_points.append(models.PointStruct(id=cid, vector=vec, payload=pl))
                else:
                    pl = {
                        "id": group_id,
                        "content": new_chunks[0],
                        "created_at": created_at,
                        "updated_at": now_iso,
                        "recall_count": recall_count,
                        "last_recalled_at": last_recalled,
                    }
                    if final_tags is not None:
                        pl["tags"] = final_tags
                    new_points.append(models.PointStruct(id=group_id, vector=vectors[0], payload=pl))

                await self.client.upsert(collection_name=self.collection, points=new_points)
                content_changed = True
            elif old_text is not None and new_text is not None:
                matching = [
                    p for p in points if old_text in str((p.payload or {}).get("content", ""))
                ]
                if not matching:
                    return {"updated": False, "id": group_id, "error": "old_text_not_found"}

                updated_contents: list[tuple[Any, str]] = []
                for p in matching:
                    cur = str((p.payload or {}).get("content", ""))
                    rep = cur.replace(old_text, new_text).strip()
                    if rep == cur:
                        return {"updated": False, "id": group_id, "error": "no_change"}
                    if not rep:
                        raise ValueError("content must be non-empty")
                    updated_contents.append((p, rep))

                vectors = await self._encode_texts([c for _, c in updated_contents])
                upsert_pts: list[models.PointStruct] = []
                matching_ids = set()
                for (p, new_c), vec in zip(updated_contents, vectors):
                    pid = str(p.id)
                    matching_ids.add(pid)
                    pl = {**(p.payload or {}), "content": new_c, "updated_at": now_iso}
                    if tags is not None:
                        pl["tags"] = tags
                    upsert_pts.append(models.PointStruct(id=pid, vector=vec, payload=pl))
                await self.client.upsert(collection_name=self.collection, points=upsert_pts)

                if tags is not None:
                    sibling_ids = [str(p.id) for p in points if str(p.id) not in matching_ids]
                    if sibling_ids:
                        await self.client.set_payload(
                            collection_name=self.collection,
                            payload={"tags": tags, "updated_at": now_iso},
                            points=sibling_ids,
                        )
                content_changed = True
            else:
                await self.client.set_payload(
                    collection_name=self.collection,
                    payload={"tags": tags, "updated_at": now_iso},
                    points=models.FilterSelector(filter=self._group_filter(group_id)),
                )

            changes: dict[str, bool] = {}
            if content_changed:
                changes["content"] = True
            if tags is not None:
                changes["tags"] = True
            update_type = (
                "partial_replace"
                if (old_text is not None and new_text is not None)
                else ("full_replace" if content is not None else "tags_only")
            )
            return {
                "updated": True,
                "id": group_id,
                "changes": changes,
                "update_type": update_type,
            }

        # ── Single-point memory path ───────────────────────────────────
        point = points[0]
        update_payload: dict[str, Any] = {"updated_at": now_iso}
        if content is not None:
            update_payload["content"] = content
        if tags is not None:
            update_payload["tags"] = tags

        if content is not None:
            new_vector = (await self._encode_texts([content]))[0]
            original_payload = point.payload or {}
            merged_payload = {**original_payload, **update_payload}
            await self.client.upsert(
                collection_name=self.collection,
                points=[
                    models.PointStruct(
                        id=memory_id,
                        vector=new_vector,
                        payload=merged_payload,
                    )
                ],
            )
            content_changed = True
        elif old_text is not None and new_text is not None:
            original_payload = point.payload or {}
            current_content = str(original_payload.get("content", ""))
            if old_text not in current_content:
                return {"updated": False, "id": memory_id, "error": "old_text_not_found"}
            new_content = current_content.replace(old_text, new_text).strip()
            if new_content == current_content:
                return {"updated": False, "id": memory_id, "error": "no_change"}
            if not new_content:
                raise ValueError("content must be non-empty")
            new_vector = (await self._encode_texts([new_content]))[0]
            merged_payload = {
                **original_payload,
                "content": new_content,
                "updated_at": now_iso,
            }
            if tags is not None:
                merged_payload["tags"] = tags
            await self.client.upsert(
                collection_name=self.collection,
                points=[
                    models.PointStruct(
                        id=memory_id,
                        vector=new_vector,
                        payload=merged_payload,
                    )
                ],
            )
            content_changed = True
        else:
            await self.client.set_payload(
                collection_name=self.collection,
                payload={"tags": tags, "updated_at": now_iso},
                points=[memory_id],
            )

        changes = {}
        if content_changed:
            changes["content"] = True
        if tags is not None:
            changes["tags"] = True

        update_type = (
            "partial_replace"
            if (old_text is not None and new_text is not None)
            else ("full_replace" if content is not None else "tags_only")
        )
        return {
            "updated": True,
            "id": memory_id,
            "changes": changes,
            "update_type": update_type,
        }

    async def delete_memory(
        self,
        memory_id: str,
    ) -> dict[str, Any]:
        """Delete a memory by ID (supports both single-point ID and chunked group_id)."""
        await self._ensure_collection()

        group_id, points = await self._resolve_memory(memory_id)
        if not points:
            return {"deleted": False, "id": memory_id, "error": "not_found"}

        if group_id is not None:
            await self.client.delete(
                collection_name=self.collection,
                points_selector=models.FilterSelector(filter=self._group_filter(group_id)),
            )
            return {"deleted": True, "id": group_id, "deleted_chunks": len(points)}

        await self.client.delete(
            collection_name=self.collection,
            points_selector=models.PointIdsList(points=[memory_id]),
        )
        return {"deleted": True, "id": memory_id}
