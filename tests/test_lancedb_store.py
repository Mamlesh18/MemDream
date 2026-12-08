"""LanceDB: what the shared conformance suite does not cover.

The conformance suite runs this store for real (it is embedded, no server).
These pin the LanceDB-specific promises: a table shared by several store
instances (processes, machines) sees each other's writes, filters are safe
against quoting, and a table built for another vector width is refused.
"""

from __future__ import annotations

import pytest

pytest.importorskip("lancedb", reason="lancedb not installed")

from memdream.engine.core.config import Settings  # noqa: E402
from memdream.engine.core.exceptions import ProviderError  # noqa: E402
from memdream.engine.models.scope import MemoryScope  # noqa: E402
from memdream.engine.providers.vector_store.base import VectorRecord  # noqa: E402
from memdream.engine.providers.vector_store.lancedb_store import (  # noqa: E402
    LanceDBVectorStore,
    sql_string,
)

pytestmark = pytest.mark.asyncio

DIM = 4
ALICE = MemoryScope(user_id="alice")
BOB = MemoryScope(user_id="bob")


async def test_two_store_instances_share_one_table(tmp_path):
    """Two workers (or machines, with an s3:// path) on one table: a memory
    written by one is found by the other on its next read."""
    writer = LanceDBVectorStore(uri=str(tmp_path), dimensions=DIM)
    reader = LanceDBVectorStore(uri=str(tmp_path), dimensions=DIM)
    try:
        assert await reader.count(ALICE) == 0  # reader opened the table first
        await writer.upsert(ALICE, [VectorRecord("m1", [1, 0, 0, 0])])

        assert await reader.count(ALICE) == 1
        (hit,) = await reader.search(ALICE, [1, 0, 0, 0])
        assert hit.memory_id == "m1"
        assert hit.score == pytest.approx(1.0)
    finally:
        await writer.close()
        await reader.close()


async def test_quotes_in_ids_cannot_widen_a_filter(tmp_path):
    store = LanceDBVectorStore(uri=str(tmp_path), dimensions=DIM)
    try:
        await store.upsert(BOB, [VectorRecord("secret", [1, 0, 0, 0])])
        hostile = "x' OR scope_key = scope_key OR memory_id = 'x"
        await store.upsert(ALICE, [VectorRecord(hostile, [0, 1, 0, 0])])

        hits = await store.search(ALICE, [1, 0, 0, 0], allowed_ids={hostile})
        assert [h.memory_id for h in hits] == [hostile]
        await store.delete(ALICE, [hostile])
        assert await store.count(BOB) == 1
    finally:
        await store.close()


async def test_sql_string_escapes_quotes():
    assert sql_string("it's") == "'it''s'"


async def test_metadata_round_trips(tmp_path):
    store = LanceDBVectorStore(uri=str(tmp_path), dimensions=DIM)
    try:
        await store.upsert(ALICE, [VectorRecord("m1", [1, 0, 0, 0],
                                                metadata={"type": "profile", "n": 2})])
        (hit,) = await store.search(ALICE, [1, 0, 0, 0])
        assert hit.metadata == {"type": "profile", "n": 2}
    finally:
        await store.close()


async def test_a_table_of_another_width_is_refused(tmp_path):
    narrow = LanceDBVectorStore(uri=str(tmp_path), dimensions=DIM)
    await narrow.upsert(ALICE, [VectorRecord("m1", [1, 0, 0, 0])])
    await narrow.close()

    wide = LanceDBVectorStore(uri=str(tmp_path), dimensions=DIM * 2)
    with pytest.raises(ProviderError, match="DREAM_LANCEDB_TABLE"):
        await wide.search(ALICE, [1.0] * (DIM * 2))


async def test_shorthand_and_factory(tmp_path):
    from memdream.engine.core.shorthand import expand
    from memdream.engine.providers.vector_store.factory import build_vector_store

    resolved = expand({"vector": f"lancedb:{tmp_path}"})
    assert resolved == {"vector_provider": "lancedb", "lancedb_uri": str(tmp_path)}

    store = build_vector_store(Settings(_env_file=None, **resolved), dimensions=DIM)
    try:
        assert store.name == "lancedb"
        assert await store.health_check()
    finally:
        await store.close()
