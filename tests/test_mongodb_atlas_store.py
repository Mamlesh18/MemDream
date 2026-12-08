"""MongoDB Atlas Vector Search: what the shared conformance suite cannot see.

The conformance suite (`test_vector_store_conformance.py`) runs this store
against an in-process Atlas stand-in and, with DREAM_TEST_ATLAS_URI, a real
deployment. These tests pin the Atlas-specific parts: the query Atlas is sent,
score rescaling, the index definition, and read-your-writes.
"""

from __future__ import annotations

import pytest

from memdream.engine.core.config import Settings
from memdream.engine.core.exceptions import ProviderError
from memdream.engine.models.scope import MemoryScope
from memdream.engine.providers.vector_store.base import VectorRecord
from memdream.engine.providers.vector_store.mongodb_atlas_store import (
    MongoAtlasVectorStore,
    cosine_from_score,
)
from tests._atlas_fake import FakeAtlasClient

pytestmark = pytest.mark.asyncio

DIM = 4
ALICE = MemoryScope(user_id="alice")
BOB = MemoryScope(user_id="bob")


def _store(client: FakeAtlasClient | None = None, **kwargs) -> MongoAtlasVectorStore:
    return MongoAtlasVectorStore(uri="", client=client or FakeAtlasClient(),
                                 dimensions=DIM, **kwargs)


def _collection(store: MongoAtlasVectorStore):
    return store._collection


async def test_scores_are_converted_back_to_raw_cosine():
    assert cosine_from_score(1.0) == 1.0
    assert cosine_from_score(0.5) == 0.0
    assert cosine_from_score(0.0) == -1.0


async def test_the_query_prefilters_on_scope_and_allowed_ids():
    store = _store()
    stage = store.pipeline(ALICE, [1, 0, 0, 0], 5, {"m2", "m1"})[0]["$vectorSearch"]

    assert stage["filter"] == {
        "$and": [{"scope_key": {"$eq": ALICE.scope_key}}, {"memory_id": {"$in": ["m1", "m2"]}}]
    }
    assert stage["limit"] == 5
    assert stage["numCandidates"] >= 100
    assert stage["path"] == "embedding"


async def test_the_index_declares_its_filters_and_width():
    fields = {f["path"]: f for f in _store().index_definition()["fields"]}

    assert fields["embedding"] == {"type": "vector", "path": "embedding",
                                   "numDimensions": DIM, "similarity": "cosine"}
    assert fields["scope_key"]["type"] == fields["memory_id"]["type"] == "filter"


async def test_index_is_created_once_and_reused():
    client = FakeAtlasClient()
    first = _store(client)
    await first.upsert(ALICE, [VectorRecord("m1", [1, 0, 0, 0])])
    second = _store(client)
    await second.search(ALICE, [1, 0, 0, 0])

    assert len(_collection(first).search_indexes) == 1


async def test_an_index_of_another_width_is_refused():
    client = FakeAtlasClient()
    await _store(client).upsert(ALICE, [VectorRecord("m1", [1, 0, 0, 0])])
    wider = MongoAtlasVectorStore(uri="", client=client, dimensions=DIM * 2)

    with pytest.raises(ProviderError, match="DREAM_ATLAS_VECTOR_INDEX"):
        await wider.search(ALICE, [1.0] * (DIM * 2))


async def test_metadata_cannot_overwrite_the_scope():
    store = _store()
    await store.upsert(ALICE, [VectorRecord("m1", [1, 0, 0, 0],
                                            metadata={"scope_key": BOB.scope_key})])

    assert await store.search(BOB, [1, 0, 0, 0]) == []
    (hit,) = await store.search(ALICE, [1, 0, 0, 0])
    assert hit.metadata == {"scope_key": BOB.scope_key}


async def test_the_same_memory_id_in_two_scopes_is_two_vectors():
    store = _store()
    await store.upsert(ALICE, [VectorRecord("m1", [1, 0, 0, 0])])
    await store.upsert(BOB, [VectorRecord("m1", [0, 1, 0, 0])])

    assert await store.count(ALICE) == await store.count(BOB) == 1
    (hit,) = await store.search(ALICE, [1, 0, 0, 0])
    assert hit.score == pytest.approx(1.0)


async def test_a_write_is_searchable_as_soon_as_it_returns():
    """Atlas indexes after acknowledging. Dedup searches right after a write,
    so the store waits for its own write to become visible."""
    store = _store(FakeAtlasClient(lag=4), wait_for_index=5.0)
    await store.upsert(ALICE, [VectorRecord("m1", [1, 0, 0, 0])])

    assert [h.memory_id for h in await store.search(ALICE, [1, 0, 0, 0])] == ["m1"]


async def test_an_updated_vector_is_waited_for_not_just_the_id():
    store = _store(FakeAtlasClient(lag=4), wait_for_index=5.0)
    await store.upsert(ALICE, [VectorRecord("m1", [1, 0, 0, 0])])
    await store.upsert(ALICE, [VectorRecord("m1", [0, 1, 0, 0])])

    (hit,) = await store.search(ALICE, [0, 1, 0, 0])
    assert hit.score == pytest.approx(1.0)


async def test_waiting_can_be_turned_off():
    store = _store(FakeAtlasClient(lag=50), wait_for_index=0)
    await store.upsert(ALICE, [VectorRecord("m1", [1, 0, 0, 0])])

    # Acknowledged and counted, but the index has not caught up yet.
    assert await store.count(ALICE) == 1
    assert await store.search(ALICE, [1, 0, 0, 0]) == []


async def test_a_lagging_index_does_not_hang_a_write():
    store = _store(FakeAtlasClient(lag=10_000), wait_for_index=0.3)
    await store.upsert(ALICE, [VectorRecord("m1", [1, 0, 0, 0])])  # returns


async def test_a_deployment_without_vector_search_says_so():
    from pymongo.errors import OperationFailure

    client = FakeAtlasClient()

    async def unsupported(model):
        raise OperationFailure("Search index commands are not supported on this deployment")

    client["memdream"]["memdream_vectors"].create_search_index = unsupported
    with pytest.raises(ProviderError, match="mongodb-atlas-local"):
        await _store(client).upsert(ALICE, [VectorRecord("m1", [1, 0, 0, 0])])


async def test_the_factory_reuses_memdreams_own_mongodb():
    from memdream.engine.providers.vector_store.factory import build_vector_store

    store = build_vector_store(
        Settings(_env_file=None, vector_provider="mongodb_atlas",
                 mongodb_uri="mongodb://db.internal:27017", mongodb_database="prod"),
        dimensions=DIM,
    )
    try:
        assert store.name == "mongodb_atlas"
        assert store._database == "prod"
    finally:
        await store.close()
