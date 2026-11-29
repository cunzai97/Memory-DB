"""Tests for the memory service (mock Qdrant + embedding API)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from memory_simple.service import MemoryService


@pytest.fixture(autouse=True)
def mock_qdrant():
    """Replace AsyncQdrantClient with a fully async-mocked instance."""
    client = AsyncMock()
    collections_resp = MagicMock()
    collections_resp.collections = []
    client.get_collections.return_value = collections_resp
    # query_points for dedup check returns empty (no duplicates)
    dup_response = MagicMock()
    dup_response.points = []
    client.query_points.return_value = dup_response
    # scroll for hybrid search returns empty by default
    client.scroll.return_value = ([], None)
    with patch("memory_simple.service.AsyncQdrantClient", return_value=client):
        yield client


@pytest.fixture(autouse=True)
def mock_encode():
    """Replace the embedding API calls."""

    async def fake_encode(text, url=None):
        return [0.1] * 1024

    async def fake_encode_batch(texts, url=None):
        return [[0.1] * 1024 for _ in texts]

    with patch("memory_simple.service._encode", new=fake_encode):
        with patch("memory_simple.service._encode_batch", new=fake_encode_batch):
            yield


@pytest.fixture
def svc(mock_qdrant, mock_encode) -> MemoryService:
    return MemoryService()


@pytest.mark.asyncio
async def test_store_memory(svc, mock_qdrant):
    result = await svc.store_memory(content="Hello world")
    assert "id" in result
    assert result["deduped"] is False
    call_args = mock_qdrant.upsert.call_args
    points = call_args.kwargs["points"]
    assert len(points) == 1
    payload = points[0].payload
    assert payload["content"] == "Hello world"
    assert payload["recall_count"] == 0
    assert payload["last_recalled_at"] is None


@pytest.mark.asyncio
async def test_store_memory_with_tags(svc, mock_qdrant):
    await svc.store_memory(content="Test", tags=["a", "b"])
    call_args = mock_qdrant.upsert.call_args
    payload = call_args.kwargs["points"][0].payload
    assert payload["tags"] == ["a", "b"]


@pytest.mark.asyncio
async def test_store_memory_auto_chunk(mock_qdrant, mock_encode):
    svc = MemoryService(max_chunk_chars=50, chunk_overlap=10)
    long_text = "First sentence here. " * 6
    result = await svc.store_memory(content=long_text, tags=["long"])
    assert result["deduped"] is False
    assert result["chunks"] > 1
    points = mock_qdrant.upsert.call_args.kwargs["points"]
    assert len(points) == result["chunks"]
    group_ids = {p.payload["group_id"] for p in points}
    assert len(group_ids) == 1
    assert points[0].payload["chunk_index"] == 0
    assert points[0].payload["chunk_total"] == result["chunks"]


@pytest.mark.asyncio
async def test_store_memory_dedup_preserves_stats_and_merges_tags(svc, mock_qdrant):
    dup_point = MagicMock()
    dup_point.id = "old-id"
    dup_point.score = 0.92
    dup_point.payload = {
        "content": "Old text",
        "created_at": "2026-01-01T00:00:00+00:00",
        "recall_count": 7,
        "last_recalled_at": "2026-06-01T00:00:00+00:00",
        "tags": ["python"],
    }

    dup_response = MagicMock()
    dup_response.points = [dup_point]
    mock_qdrant.query_points.return_value = dup_response

    result = await svc.store_memory(content="Almost the same", tags=["typing"])
    assert result["deduped"] is True
    assert result["id"] == "old-id"
    assert result["replaced_id"] == "old-id"
    mock_qdrant.delete.assert_not_called()

    point = mock_qdrant.upsert.call_args.kwargs["points"][0]
    assert point.id == "old-id"
    assert point.payload["recall_count"] == 7
    assert point.payload["created_at"] == "2026-01-01T00:00:00+00:00"
    assert point.payload["tags"] == ["python", "typing"]
    assert "updated_at" in point.payload


@pytest.mark.asyncio
async def test_store_memory_empty_content_rejected(svc, mock_qdrant):
    with pytest.raises(ValueError, match="non-empty"):
        await svc.store_memory(content="")

    with pytest.raises(ValueError, match="non-empty"):
        await svc.store_memory(content="   ")


@pytest.mark.asyncio
async def test_get_memories(svc, mock_qdrant):
    from qdrant_client.http.models import ScoredPoint

    mock_point = MagicMock(spec=ScoredPoint)
    mock_point.id = "test-id"
    mock_point.score = 0.95
    mock_point.payload = {
        "content": "Hello world",
        "created_at": "2026-01-01T00:00:00Z",
        "tags": ["a"],
        "recall_count": 3,
        "last_recalled_at": "2026-06-01T00:00:00Z",
    }

    response = MagicMock()
    response.points = [mock_point]
    mock_qdrant.query_points.return_value = response

    results = await svc.get_memories(query="hello")
    assert len(results) == 1
    assert results[0]["id"] == "test-id"
    assert results[0]["content"] == "Hello world"
    assert results[0]["score"] == 0.95
    assert results[0]["recall_count"] == 3
    assert results[0]["last_recalled_at"] == "2026-06-01T00:00:00Z"

    mock_qdrant.set_payload.assert_called_once()
    call_kwargs = mock_qdrant.set_payload.call_args.kwargs
    assert call_kwargs["payload"]["recall_count"] == 4


@pytest.mark.asyncio
async def test_get_memories_empty(svc, mock_qdrant):
    response = MagicMock()
    response.points = []
    mock_qdrant.query_points.return_value = response

    results = await svc.get_memories(query="hello")
    assert results == []
    mock_qdrant.set_payload.assert_not_called()


@pytest.mark.asyncio
async def test_get_memories_min_score_excludes_recall_update(svc, mock_qdrant):
    from qdrant_client.http.models import ScoredPoint

    high_point = MagicMock(spec=ScoredPoint)
    high_point.id = "high-id"
    high_point.score = 0.92
    high_point.payload = {"content": "High score", "recall_count": 0}

    low_point = MagicMock(spec=ScoredPoint)
    low_point.id = "low-id"
    low_point.score = 0.35
    low_point.payload = {"content": "Low score", "recall_count": 0}

    response = MagicMock()
    response.points = [high_point, low_point]
    mock_qdrant.query_points.return_value = response

    results = await svc.get_memories(query="test", min_score=0.8)
    assert len(results) == 1
    assert results[0]["id"] == "high-id"
    assert results[0]["score"] == 0.92

    # Only high-id should have recall_count incremented
    mock_qdrant.set_payload.assert_called_once()
    assert mock_qdrant.set_payload.call_args.kwargs["points"] == ["high-id"]


@pytest.mark.asyncio
async def test_get_memories_with_tags_and_days_filter(svc, mock_qdrant):
    response = MagicMock()
    response.points = []
    mock_qdrant.query_points.return_value = response

    await svc.get_memories(query="config", tags=["infra"], days=7)
    call_kwargs = mock_qdrant.query_points.call_args.kwargs
    q_filter = call_kwargs["query_filter"]
    assert q_filter is not None
    assert len(q_filter.must) == 2


@pytest.mark.asyncio
async def test_get_memories_hybrid_keyword_match(svc, mock_qdrant):
    response = MagicMock()
    response.points = []
    mock_qdrant.query_points.return_value = response

    kw_point = MagicMock()
    kw_point.id = "kw-id"
    kw_point.payload = {
        "content": "Fix ERR_CONNECTION_REFUSED on port 6333",
        "created_at": "2026-11-28T00:00:00+00:00",
        "recall_count": 1,
    }
    mock_qdrant.scroll.return_value = ([kw_point], None)

    results = await svc.get_memories(query="ERR_CONNECTION_REFUSED", min_score=0.5, hybrid=True)
    assert len(results) == 1
    assert results[0]["id"] == "kw-id"
    assert results[0]["score"] >= 0.5


@pytest.mark.asyncio
async def test_get_memories_group_dedup(svc, mock_qdrant):
    from qdrant_client.http.models import ScoredPoint

    p1 = MagicMock(spec=ScoredPoint)
    p1.id = "chunk-1"
    p1.score = 0.90
    p1.payload = {"content": "chunk 1", "group_id": "g1", "recall_count": 0}

    p2 = MagicMock(spec=ScoredPoint)
    p2.id = "chunk-2"
    p2.score = 0.85
    p2.payload = {"content": "chunk 2", "group_id": "g1", "recall_count": 0}

    response = MagicMock()
    response.points = [p1, p2]
    mock_qdrant.query_points.return_value = response

    results = await svc.get_memories(query="chunk", limit=5)
    assert len(results) == 1
    assert results[0]["id"] == "chunk-1"


@pytest.mark.asyncio
async def test_get_memories_recency_rerank(svc, mock_qdrant):
    from qdrant_client.http.models import ScoredPoint

    old_point = MagicMock(spec=ScoredPoint)
    old_point.id = "old-id"
    old_point.score = 0.85
    old_point.payload = {
        "content": "old",
        "created_at": "2024-01-01T00:00:00+00:00",
        "recall_count": 0,
    }

    new_point = MagicMock(spec=ScoredPoint)
    new_point.id = "new-id"
    new_point.score = 0.85
    new_point.payload = {
        "content": "new",
        "created_at": "2026-11-28T00:00:00+00:00",
        "recall_count": 3,
    }

    response = MagicMock()
    response.points = [old_point, new_point]
    mock_qdrant.query_points.return_value = response

    results = await svc.get_memories(query="test", limit=5)
    assert [r["id"] for r in results] == ["new-id", "old-id"]


@pytest.mark.asyncio
async def test_update_memory_content_only(svc, mock_qdrant):
    mock_point = MagicMock()
    mock_point.payload = {
        "content": "old content",
        "created_at": "2026-01-01T00:00:00Z",
        "recall_count": 0,
    }
    mock_qdrant.retrieve.return_value = [mock_point]

    result = await svc.update_memory(memory_id="test-id", content="new content")
    assert result["updated"] is True
    assert result["id"] == "test-id"
    assert result["changes"]["content"] is True
    assert result["update_type"] == "full_replace"

    mock_qdrant.upsert.assert_called_once()
    point = mock_qdrant.upsert.call_args.kwargs["points"][0]
    assert point.id == "test-id"
    assert point.payload["content"] == "new content"
    assert "updated_at" in point.payload
    assert len(point.vector) == 1024


@pytest.mark.asyncio
async def test_update_memory_partial_replace_changes(svc, mock_qdrant):
    mock_point = MagicMock()
    mock_point.payload = {
        "content": "hello old world",
        "created_at": "2026-01-01T00:00:00Z",
        "recall_count": 0,
    }
    mock_qdrant.retrieve.return_value = [mock_point]

    result = await svc.update_memory(
        memory_id="test-id",
        old_text="old",
        new_text="new",
    )
    assert result["updated"] is True
    assert result["update_type"] == "partial_replace"
    assert result["changes"] == {"content": True}
    point = mock_qdrant.upsert.call_args.kwargs["points"][0]
    assert point.payload["content"] == "hello new world"


@pytest.mark.asyncio
async def test_update_memory_tags_only(svc, mock_qdrant):
    mock_point = MagicMock()
    mock_point.payload = {
        "content": "unchanged content",
        "created_at": "2026-01-01T00:00:00Z",
        "recall_count": 0,
    }
    mock_qdrant.retrieve.return_value = [mock_point]

    result = await svc.update_memory(memory_id="test-id", tags=["new-tag"])
    assert result["updated"] is True
    assert result["changes"]["tags"] is True

    mock_qdrant.set_payload.assert_called_once()
    call_kwargs = mock_qdrant.set_payload.call_args.kwargs
    assert call_kwargs["payload"]["tags"] == ["new-tag"]
    assert call_kwargs["points"] == ["test-id"]


@pytest.mark.asyncio
async def test_update_memory_both(svc, mock_qdrant):
    mock_point = MagicMock()
    mock_point.payload = {
        "content": "old",
        "created_at": "2026-01-01T00:00:00Z",
        "recall_count": 0,
    }
    mock_qdrant.retrieve.return_value = [mock_point]

    result = await svc.update_memory(
        memory_id="test-id", content="new", tags=["a", "b"]
    )
    assert result["updated"] is True
    assert result["changes"]["content"] is True
    assert result["changes"]["tags"] is True

    mock_qdrant.upsert.assert_called_once()
    point = mock_qdrant.upsert.call_args.kwargs["points"][0]
    assert point.payload["content"] == "new"
    assert point.payload["tags"] == ["a", "b"]


@pytest.mark.asyncio
async def test_update_memory_not_found(svc, mock_qdrant):
    mock_qdrant.retrieve.return_value = []

    result = await svc.update_memory(memory_id="no-such-id", content="x")
    assert result["updated"] is False
    assert result["id"] == "no-such-id"
    assert result["error"] == "not_found"
    mock_qdrant.upsert.assert_not_called()
    mock_qdrant.set_payload.assert_not_called()


@pytest.mark.asyncio
async def test_update_memory_no_fields(svc, mock_qdrant):
    mock_qdrant.retrieve.return_value = [MagicMock()]

    result = await svc.update_memory(memory_id="test-id")
    assert result["updated"] is False
    assert result["error"] == "no_fields_provided"
    mock_qdrant.upsert.assert_not_called()
    mock_qdrant.set_payload.assert_not_called()


@pytest.mark.asyncio
async def test_update_memory_empty_content_rejected(svc, mock_qdrant):
    mock_qdrant.retrieve.return_value = [MagicMock()]

    with pytest.raises(ValueError, match="non-empty"):
        await svc.update_memory(memory_id="test-id", content="   ")

    with pytest.raises(ValueError, match="non-empty"):
        await svc.update_memory(memory_id="test-id", content="")


@pytest.mark.asyncio
async def test_delete_long_memory_by_group_id(svc, mock_qdrant):
    mock_qdrant.retrieve.return_value = []
    c1 = MagicMock(id="chunk-1", payload={"group_id": "g-123", "chunk_index": 0})
    c2 = MagicMock(id="chunk-2", payload={"group_id": "g-123", "chunk_index": 1})
    mock_qdrant.scroll.return_value = ([c1, c2], None)

    result = await svc.delete_memory(memory_id="g-123")
    assert result == {"deleted": True, "id": "g-123", "deleted_chunks": 2}
    mock_qdrant.delete.assert_called_once()


@pytest.mark.asyncio
async def test_delete_long_memory_by_chunk_id(svc, mock_qdrant):
    c1 = MagicMock(id="chunk-1", payload={"group_id": "g-123", "chunk_index": 0})
    c2 = MagicMock(id="chunk-2", payload={"group_id": "g-123", "chunk_index": 1})
    mock_qdrant.retrieve.return_value = [c1]
    mock_qdrant.scroll.return_value = ([c1, c2], None)

    result = await svc.delete_memory(memory_id="chunk-1")
    assert result == {"deleted": True, "id": "g-123", "deleted_chunks": 2}
    mock_qdrant.delete.assert_called_once()


@pytest.mark.asyncio
async def test_update_long_memory_tags_only_by_group_id(svc, mock_qdrant):
    mock_qdrant.retrieve.return_value = []
    c1 = MagicMock(id="chunk-1", payload={"group_id": "g-123", "chunk_index": 0})
    c2 = MagicMock(id="chunk-2", payload={"group_id": "g-123", "chunk_index": 1})
    mock_qdrant.scroll.return_value = ([c1, c2], None)

    result = await svc.update_memory(memory_id="g-123", tags=["new-tag"])
    assert result["updated"] is True
    assert result["id"] == "g-123"
    assert result["update_type"] == "tags_only"
    assert result["changes"] == {"tags": True}
    mock_qdrant.set_payload.assert_called_once()


@pytest.mark.asyncio
async def test_update_long_memory_full_replace_by_group_id(svc, mock_qdrant):
    mock_qdrant.retrieve.return_value = []
    c1 = MagicMock(
        id="chunk-1",
        payload={
            "group_id": "g-123",
            "chunk_index": 0,
            "created_at": "2026-01-01T00:00:00+00:00",
            "recall_count": 4,
            "tags": ["orig"],
        },
    )
    c2 = MagicMock(
        id="chunk-2",
        payload={"group_id": "g-123", "chunk_index": 1, "recall_count": 2},
    )
    mock_qdrant.scroll.return_value = ([c1, c2], None)

    result = await svc.update_memory(memory_id="g-123", content="short updated text")
    assert result["updated"] is True
    assert result["id"] == "g-123"
    assert result["update_type"] == "full_replace"
    assert result["changes"] == {"content": True}
    mock_qdrant.delete.assert_called_once()
    upserted = mock_qdrant.upsert.call_args.kwargs["points"][0]
    assert upserted.id == "g-123"
    assert upserted.payload["recall_count"] == 4
    assert upserted.payload["tags"] == ["orig"]


@pytest.mark.asyncio
async def test_update_long_memory_partial_replace_by_chunk_id(svc, mock_qdrant):
    c1 = MagicMock(
        id="chunk-1",
        payload={"group_id": "g-123", "chunk_index": 0, "content": "part one old"},
    )
    c2 = MagicMock(
        id="chunk-2",
        payload={"group_id": "g-123", "chunk_index": 1, "content": "part two"},
    )
    mock_qdrant.retrieve.return_value = [c1]
    mock_qdrant.scroll.return_value = ([c1, c2], None)

    result = await svc.update_memory(memory_id="chunk-1", old_text="old", new_text="new")
    assert result["updated"] is True
    assert result["id"] == "g-123"
    assert result["update_type"] == "partial_replace"
    assert result["changes"] == {"content": True}
    upserted = mock_qdrant.upsert.call_args.kwargs["points"]
    assert len(upserted) == 1
    assert upserted[0].id == "chunk-1"
    assert upserted[0].payload["content"] == "part one new"
