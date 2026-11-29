"""Tests for admin operations — list, export, import, rebuild, purge."""

import json
import os
import tempfile
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from memory_simple.admin import MemoryAdmin
from memory_simple.service import MemoryService


@pytest.fixture
def mock_qdrant():
    """Replace AsyncQdrantClient with a fully async-mocked instance."""
    client = AsyncMock()
    collections_resp = MagicMock()
    collections_resp.collections = []
    client.get_collections.return_value = collections_resp

    # Default: scroll returns empty
    client.scroll.return_value = ([], None)
    # Default: query_points returns empty
    response = MagicMock()
    response.points = []
    client.query_points.return_value = response

    with patch("memory_simple.service.AsyncQdrantClient", return_value=client):
        yield client


@pytest.fixture
def mock_encode():
    """Replace the embedding API calls."""

    async def fake_encode(text, url=None):
        return [0.1] * 1024

    async def fake_encode_batch(texts, url=None):
        return [[0.1] * 1024 for _ in texts]

    with patch("memory_simple.service._encode", new=fake_encode):
        with patch("memory_simple.service._encode_batch", new=fake_encode_batch):
            with patch("memory_simple.admin._encode_batch", new=fake_encode_batch):
                yield


@pytest.fixture
def admin(mock_qdrant, mock_encode) -> MemoryAdmin:
    svc = MemoryService(vector_size=1024)
    return MemoryAdmin(service=svc)


# ── list_memories ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_list_memories_empty(admin, mock_qdrant):
    results = await admin.list_memories()
    assert results == []


@pytest.mark.asyncio
async def test_list_memories_with_data(admin, mock_qdrant):
    mock_point = MagicMock()
    mock_point.id = "test-id"
    mock_point.payload = {
        "content": "Test memory",
        "created_at": "2026-01-01T00:00:00Z",
        "tags": ["test"],
        "recall_count": 2,
        "last_recalled_at": "2026-06-01T00:00:00Z",
    }

    mock_qdrant.scroll.return_value = ([mock_point], None)

    results = await admin.list_memories(limit=10)
    assert len(results) == 1
    assert results[0]["id"] == "test-id"
    assert results[0]["content"] == "Test memory"


# ── export_to_json ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_export_to_json(admin, mock_qdrant):
    mock_point = MagicMock()
    mock_point.id = "export-id"
    mock_point.payload = {
        "content": "Export test",
        "created_at": "2026-01-01T00:00:00Z",
        "recall_count": 0,
    }

    mock_qdrant.scroll.return_value = ([mock_point], None)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        export_path = f.name

    try:
        result = await admin.export_to_json(export_path)
        assert result["total_count"] == 1
        assert result["path"] == export_path

        with open(export_path) as f:
            data = json.load(f)
        assert data["total_count"] == 1
        assert len(data["memories"]) == 1
        assert data["memories"][0]["content"] == "Export test"
    finally:
        os.unlink(export_path)


# ── import_from_json ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_import_from_json(admin, mock_qdrant):
    import_data = {
        "exported_at": "2026-01-01T00:00:00Z",
        "total_count": 2,
        "memories": [
            {"id": "old-1", "content": "First memory"},
            {"id": "old-2", "content": "Second memory"},
        ],
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(import_data, f)
        import_path = f.name

    try:
        result = await admin.import_from_json(import_path, dedup_threshold=0)
        assert result["imported"] == 2
        assert result["path"] == import_path
        # Batch upsert called once for 2 items
        assert mock_qdrant.upsert.call_count == 1
        assert len(mock_qdrant.upsert.call_args.kwargs["points"]) == 2
    finally:
        os.unlink(import_path)


# ── rebuild_index ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_rebuild_index(admin, mock_qdrant):
    mock_point = MagicMock()
    mock_point.id = "rebuild-id"
    mock_point.payload = {
        "id": "rebuild-id",
        "content": "Rebuild test",
        "created_at": "2026-01-01T00:00:00Z",
        "recall_count": 5,
        "last_recalled_at": "2026-06-01T00:00:00Z",
    }

    mock_qdrant.scroll.return_value = ([mock_point], None)

    result = await admin.rebuild_index()

    assert result["total"] == 1
    assert result["rebuilt"] == 1
    assert result["errors"] == 0

    mock_qdrant.upsert.assert_called_once()
    points = mock_qdrant.upsert.call_args.kwargs["points"]
    assert len(points) == 1
    assert points[0].id == "rebuild-id"
    payload = points[0].payload
    assert payload["id"] == "rebuild-id"
    assert payload["recall_count"] == 5
    assert payload["created_at"] == "2026-01-01T00:00:00Z"
    assert len(points[0].vector) == 1024


@pytest.mark.asyncio
async def test_rebuild_index_with_new_url_and_dim_change(admin, mock_qdrant):
    mock_point = MagicMock()
    mock_point.id = "rebuild-id"
    mock_point.payload = {
        "content": "Rebuild with new model",
        "recall_count": 0,
    }

    mock_qdrant.scroll.return_value = ([mock_point], None)

    async def fake_new_dim_batch(texts, url=None):
        return [[0.2] * 1536 for _ in texts]

    with patch("memory_simple.admin._encode_batch", new=fake_new_dim_batch):
        result = await admin.rebuild_index(new_embedding_url="http://new:9090/v1/embeddings")

    assert result["rebuilt"] == 1
    assert admin.service.embedding_url == "http://new:9090/v1/embeddings"
    assert admin.service.vector_size == 1536
    mock_qdrant.delete_collection.assert_called_once()
    assert mock_qdrant.create_collection.call_count >= 1


@pytest.mark.asyncio
async def test_rebuild_index_skips_empty_content(admin, mock_qdrant):
    mock_point = MagicMock()
    mock_point.id = "empty-id"
    mock_point.payload = {
        "content": "",
        "recall_count": 0,
    }

    mock_qdrant.scroll.return_value = ([mock_point], None)

    result = await admin.rebuild_index()

    assert result["total"] == 1
    assert result["rebuilt"] == 0
    mock_qdrant.upsert.assert_not_called()


# ── delete_all ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_delete_all(admin, mock_qdrant):
    result = await admin.delete_all()
    assert result["deleted"] is True
    mock_qdrant.delete.assert_called_once()


# ── purge_unused ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_purge_dry_run(admin, mock_qdrant):
    mock_point = MagicMock()
    mock_point.id = "unused-id"
    mock_point.payload = {
        "content": "Unused memory",
        "created_at": "2025-01-01T00:00:00Z",
        "recall_count": 0,
        "last_recalled_at": None,
    }

    mock_qdrant.scroll.return_value = ([mock_point], None)

    result = await admin.purge_unused(min_recall_count=0, unused_days=30, dry_run=True)

    assert result["dry_run"] is True
    assert result["would_delete"] == 1
    assert result["deleted"] == 0
    mock_qdrant.delete.assert_not_called()


@pytest.mark.asyncio
async def test_purge_execute(admin, mock_qdrant):
    mock_point = MagicMock()
    mock_point.id = "unused-id"
    mock_point.payload = {
        "content": "Unused memory",
        "created_at": "2025-01-01T00:00:00Z",
        "recall_count": 0,
        "last_recalled_at": None,
    }

    mock_qdrant.scroll.return_value = ([mock_point], None)

    result = await admin.purge_unused(min_recall_count=0, unused_days=30, dry_run=False)

    assert result["dry_run"] is False
    assert result["deleted"] == 1
    mock_qdrant.delete.assert_called_once()


@pytest.mark.asyncio
async def test_purge_respects_recall_count(admin, mock_qdrant):
    mock_point = MagicMock()
    mock_point.id = "used-id"
    mock_point.payload = {
        "content": "Used memory",
        "created_at": "2025-01-01T00:00:00Z",
        "recall_count": 5,
        "last_recalled_at": "2026-01-01T00:00:00Z",
    }

    mock_qdrant.scroll.return_value = ([mock_point], None)

    result = await admin.purge_unused(min_recall_count=0, dry_run=True)

    assert result["would_delete"] == 0


@pytest.mark.asyncio
async def test_purge_respects_unused_days(admin, mock_qdrant):
    mock_point = MagicMock()
    mock_point.id = "recent-id"
    mock_point.payload = {
        "content": "Recent memory",
        "created_at": "2026-01-01T00:00:00Z",
        "recall_count": 0,
        "last_recalled_at": datetime.now(UTC).isoformat(),
    }

    mock_qdrant.scroll.return_value = ([mock_point], None)

    result = await admin.purge_unused(min_recall_count=0, unused_days=30, dry_run=True)

    assert result["would_delete"] == 0
