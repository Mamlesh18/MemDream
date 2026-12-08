"""MongoDB Atlas Vector Search.

    vector="mongodb_atlas"     # uses DREAM_MONGODB_URI, the database MemDream already has

No extra install: the vectors live in a collection beside MemDream's own data,
reached through the same driver, so a MongoDB user needs no second service.
Works on Atlas and on local Atlas deployments (`mongodb/mongodb-atlas-local`,
`atlas deployments setup --type local`). Plain Community Server without the
search process has no `$vectorSearch`.

Isolation: one shared collection, every query pre-filtered on `scope_key`,
which the index declares as a filter field. Document ids are scope-prefixed,
so a write in one scope can never replace a vector in another.

**Read-your-writes.** Atlas updates the search index shortly *after* a write
is acknowledged. MemDream searches for related memories immediately after
storing one, so a stale index would let a duplicate slip past. After each write
this store therefore waits, briefly and bounded, until the index reflects it.
Set `wait_for_index=0` to trade that guarantee for write latency.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import Any

from memdream.engine.core.exceptions import ProviderError
from memdream.engine.core.logging import get_logger
from memdream.engine.core.metrics import VECTOR_SEARCH_LATENCY, VECTOR_SEARCHES, metrics
from memdream.engine.models.scope import MemoryScope
from memdream.engine.providers.vector_store._scope_keys import (
    isolation_fields,
    scope_fields,
    scoped_id,
)
from memdream.engine.providers.vector_store.base import VectorHit, VectorRecord, VectorStore

logger = get_logger(__name__)

#: Candidates examined per result. Atlas recommends 10-20x the limit for
#: good recall with approximate (HNSW) search.
_CANDIDATES_PER_RESULT = 20
_MAX_CANDIDATES = 10_000
#: Writes whose visibility is confirmed one by one; a larger batch (a rebuild)
#: is confirmed by its first records only.
_CONFIRM_AT_MOST = 20
_POLL_SECONDS = 0.25


def cosine_from_score(score: float) -> float:
    """Atlas reports cosine similarity rescaled to [0, 1] as (1 + cos) / 2.

    MemDream's thresholds are calibrated on raw cosine, as every other store
    returns, so the rescaling is undone here.
    """
    return 2.0 * float(score) - 1.0


class MongoAtlasVectorStore(VectorStore):
    def __init__(
        self,
        *,
        uri: str,
        database: str = "memdream",
        collection: str = "memdream_vectors",
        index_name: str = "memdream_vector_index",
        dimensions: int = 1536,
        wait_for_index: float = 10.0,
        client: Any = None,
    ) -> None:
        if client is None:
            try:
                from motor.motor_asyncio import AsyncIOMotorClient
            except ImportError as exc:  # pragma: no cover - base dependency
                raise ProviderError("The 'motor' package is required") from exc
            client = AsyncIOMotorClient(uri, appname="memdream-vectors")
            self._owns_client = True
        else:
            self._owns_client = False
        self._client = client
        self._database = database
        self._collection_name = collection
        self._index_name = index_name
        self._dimensions = dimensions
        self._wait_for_index = wait_for_index
        self._ready = False
        self._lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return "mongodb_atlas"

    @property
    def _collection(self) -> Any:
        return self._client[self._database][self._collection_name]

    # --- index ---------------------------------------------------------------- #

    def index_definition(self) -> dict[str, Any]:
        return {
            "fields": [
                {
                    "type": "vector",
                    "path": "embedding",
                    "numDimensions": self._dimensions,
                    # Cosine: embedding providers return L2-normalised vectors
                    # and the ranker expects cosine similarity.
                    "similarity": "cosine",
                },
                # Declared as filters so they are applied *before* the nearest
                # neighbour search, not to its results.
                {"type": "filter", "path": "scope_key"},
                {"type": "filter", "path": "memory_id"},
            ]
        }

    async def _ensure_index(self) -> None:
        """Create the collection and search index once, then wait until queryable.

        Lazy, so the process still boots while Atlas is briefly unreachable.
        """
        if self._ready:
            return
        async with self._lock:
            if self._ready:
                return
            from pymongo.errors import CollectionInvalid, OperationFailure
            from pymongo.operations import SearchIndexModel

            database = self._client[self._database]
            # A search index can only be created on an existing collection.
            with contextlib.suppress(CollectionInvalid):
                await database.create_collection(self._collection_name)

            existing = await self._list_index()
            if existing is None:
                try:
                    await self._collection.create_search_index(
                        SearchIndexModel(
                            definition=self.index_definition(),
                            name=self._index_name,
                            type="vectorSearch",
                        )
                    )
                    logger.info("atlas_vector_index_created", index=self._index_name,
                                dimensions=self._dimensions)
                except OperationFailure as exc:
                    message = str(exc).lower()
                    if "already exists" in message or "duplicate" in message:
                        pass  # another process won the race
                    elif "search" in message and ("not" in message or "unrecognized" in message):
                        raise ProviderError(
                            "This MongoDB deployment has no Atlas Vector Search. Use "
                            "MongoDB Atlas or a local Atlas deployment "
                            "(mongodb/mongodb-atlas-local), or another vector store.",
                            details={"error": str(exc)[:300]},
                        ) from exc
                    else:
                        raise
            else:
                self._check_dimensions(existing)

            await self._wait_until_queryable()
            self._ready = True

    async def _list_index(self) -> dict[str, Any] | None:
        cursor = self._collection.list_search_indexes(self._index_name)
        indexes = await cursor.to_list(length=None)
        return indexes[0] if indexes else None

    def _check_dimensions(self, index: dict[str, Any]) -> None:
        definition = index.get("latestDefinition") or index.get("definition") or {}
        for field in definition.get("fields", []):
            if field.get("type") == "vector" and field.get("path") == "embedding":
                width = field.get("numDimensions")
                if width and int(width) != self._dimensions:
                    raise ProviderError(
                        f"Atlas index {self._index_name!r} is {width}-dimensional but "
                        f"the embedding model returns {self._dimensions}. Use another "
                        "index name (DREAM_ATLAS_VECTOR_INDEX) or drop the old index.",
                    )

    async def _wait_until_queryable(self, timeout: float = 300.0) -> None:
        deadline = time.monotonic() + timeout
        while True:
            index = await self._list_index()
            if index and index.get("queryable"):
                return
            if time.monotonic() > deadline:
                raise ProviderError(
                    f"Atlas vector index {self._index_name!r} was not queryable after "
                    f"{int(timeout)}s (status: {index.get('status') if index else 'missing'})."
                )
            await asyncio.sleep(1.0)

    # --- writes -------------------------------------------------------------- #

    @staticmethod
    def _document(scope: MemoryScope, record: VectorRecord) -> dict[str, Any]:
        return {
            "_id": scoped_id(scope, record.memory_id),
            **scope_fields(scope),
            "memory_id": record.memory_id,
            "embedding": [float(x) for x in record.vector],
            # Nested, so caller metadata can never overwrite the isolation fields.
            "metadata": dict(record.metadata),
        }

    async def upsert(self, scope: MemoryScope, records: list[VectorRecord]) -> None:
        if not records:
            return
        await self._ensure_index()

        from pymongo import ReplaceOne

        await self._collection.bulk_write(
            [
                ReplaceOne({"_id": scoped_id(scope, r.memory_id)}, self._document(scope, r),
                           upsert=True)
                for r in records
            ],
            ordered=False,
        )
        await self._await_visible(scope, records[:_CONFIRM_AT_MOST])

    async def update(self, scope: MemoryScope, records: list[VectorRecord]) -> None:
        await self.upsert(scope, records)

    async def delete(self, scope: MemoryScope, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        await self._ensure_index()
        # By id, and the ids carry the scope: this cannot reach another tenant.
        await self._collection.delete_many(
            {"_id": {"$in": [scoped_id(scope, m) for m in memory_ids]}}
        )
        await self._await_gone(scope, set(memory_ids[:_CONFIRM_AT_MOST]))

    # --- reads --------------------------------------------------------------- #

    def pipeline(
        self,
        scope: MemoryScope,
        query_vector: list[float],
        limit: int,
        allowed_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        query_filter: dict[str, Any] = {
            key: {"$eq": value} for key, value in isolation_fields(scope).items()
        }
        if allowed_ids is not None:
            query_filter = {
                "$and": [query_filter, {"memory_id": {"$in": sorted(allowed_ids)}}]
            }
        return [
            {
                "$vectorSearch": {
                    "index": self._index_name,
                    "path": "embedding",
                    "queryVector": [float(x) for x in query_vector],
                    "numCandidates": min(
                        max(limit * _CANDIDATES_PER_RESULT, 100), _MAX_CANDIDATES
                    ),
                    "limit": limit,
                    "filter": query_filter,
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "memory_id": 1,
                    "metadata": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]

    async def _query(
        self,
        scope: MemoryScope,
        query_vector: list[float],
        limit: int,
        allowed_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        cursor = self._collection.aggregate(
            self.pipeline(scope, query_vector, limit, allowed_ids)
        )
        return await cursor.to_list(length=limit)

    async def search(
        self,
        scope: MemoryScope,
        query_vector: list[float],
        top_k: int = 10,
        allowed_ids: set[str] | None = None,
    ) -> list[VectorHit]:
        if not query_vector or top_k <= 0:
            return []
        # An empty allow-list means the pre-filter matched nothing. It must never
        # be read as "no filter".
        if allowed_ids is not None and not allowed_ids:
            return []

        await self._ensure_index()
        metrics.increment(VECTOR_SEARCHES, labels={"provider": "mongodb_atlas"})
        with metrics.timer(VECTOR_SEARCH_LATENCY, {"provider": "mongodb_atlas"}):
            rows = await self._query(scope, query_vector, top_k, allowed_ids)

        return [
            VectorHit(
                memory_id=row["memory_id"],
                score=cosine_from_score(row.get("score", 0.0)),
                metadata=row.get("metadata") or {},
            )
            for row in rows
            if row.get("memory_id")
        ][:top_k]

    async def count(self, scope: MemoryScope) -> int:
        # The collection, not the index: exact and immediately consistent.
        return int(await self._collection.count_documents(isolation_fields(scope)))

    async def clear(self, scope: MemoryScope) -> None:
        await self._ensure_index()
        await self._collection.delete_many(isolation_fields(scope))
        await self._await_scope_empty(scope)

    # --- read-your-writes ------------------------------------------------------ #

    async def _poll(self, done: Any, what: str) -> None:
        if self._wait_for_index <= 0:
            return
        deadline = time.monotonic() + self._wait_for_index
        while not await done():
            if time.monotonic() > deadline:
                logger.warning("atlas_index_lagging", waited_s=self._wait_for_index, op=what)
                return
            await asyncio.sleep(_POLL_SECONDS)

    async def _await_visible(self, scope: MemoryScope, records: list[VectorRecord]) -> None:
        async def indexed(record: VectorRecord) -> bool:
            # Searching with the record's own vector, restricted to its id: a
            # hit scoring ~1.0 means the *new* vector is indexed, not an old one.
            rows = await self._query(scope, record.vector, 1, {record.memory_id})
            return bool(rows) and cosine_from_score(rows[0].get("score", 0.0)) > 0.999

        async def done() -> bool:
            results = await asyncio.gather(*(indexed(r) for r in records))
            return all(results)

        await self._poll(done, "upsert")

    async def _await_gone(self, scope: MemoryScope, memory_ids: set[str]) -> None:
        probe = [1.0] + [0.0] * (self._dimensions - 1)

        async def done() -> bool:
            return not await self._query(scope, probe, len(memory_ids), memory_ids)

        await self._poll(done, "delete")

    async def _await_scope_empty(self, scope: MemoryScope) -> None:
        probe = [1.0] + [0.0] * (self._dimensions - 1)

        async def done() -> bool:
            return not await self._query(scope, probe, 1)

        await self._poll(done, "clear")

    # --- lifecycle ------------------------------------------------------------ #

    async def health_check(self) -> bool:
        try:
            await self._client.admin.command("ping")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("atlas_health_check_failed", error=str(exc)[:200])
            return False

    async def close(self) -> None:
        if self._owns_client:
            self._client.close()
