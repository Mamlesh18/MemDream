"""LanceDB vector store.

    pip install "memdream[lancedb]"

    vector="lancedb:./data/lancedb"            # local directory
    vector="lancedb:s3://my-bucket/memdream"   # object storage, shared by many machines

Embedded like FAISS (no server to run), but unlike FAISS one table can be
shared: by several processes on one machine, or by several machines when the
path is on S3, GCS or Azure Blob Storage. Credentials for object storage come
from the usual environment variables (AWS_*, GOOGLE_*, AZURE_*), read by
LanceDB itself.

Isolation: one table, every query pre-filtered on `scope_key` (LanceDB filters
before the vector search, not after). Row ids are scope-prefixed, so a write in
one scope can never replace a vector in another.

Consistency: by default every read checks for writes made by other
processes, so a memory stored by one worker is visible to the next. On object
storage that is one extra metadata request per read; raise
`read_consistency_seconds` to trade freshness for latency.
"""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from typing import Any

from memdream.engine.core.exceptions import ProviderError
from memdream.engine.core.logging import get_logger
from memdream.engine.core.metrics import VECTOR_SEARCH_LATENCY, VECTOR_SEARCHES, metrics
from memdream.engine.models.scope import MemoryScope
from memdream.engine.providers.vector_store._scope_keys import scope_fields, scoped_id
from memdream.engine.providers.vector_store.base import VectorHit, VectorRecord, VectorStore

logger = get_logger(__name__)


def sql_string(value: str) -> str:
    """A SQL string literal. Scope keys are digests and memory ids are
    generated, but a filter is no place to rely on that."""
    return "'" + str(value).replace("'", "''") + "'"


#: Below this, LanceDB and onnxruntime (pulled in by qdrant-client, chromadb,
#: fastembed) in one process crash it with an access violation, no traceback.
MIN_PYARROW = 19


def warn_on_old_pyarrow() -> bool:
    import pyarrow

    major = int(pyarrow.__version__.split(".")[0])
    if major >= MIN_PYARROW:
        return False
    logger.warning(
        "lancedb_old_pyarrow",
        pyarrow=pyarrow.__version__,
        hint=f"pyarrow < {MIN_PYARROW} with lancedb can crash the process when "
        "onnxruntime is also loaded. pip install 'pyarrow>=19'.",
    )
    return True


class LanceDBVectorStore(VectorStore):
    def __init__(
        self,
        *,
        uri: str = "./data/lancedb",
        table: str = "memdream",
        dimensions: int = 1536,
        read_consistency_seconds: float = 0.0,
    ) -> None:
        try:
            import lancedb  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ProviderError(
                "lancedb is required. Install with: pip install 'memdream[lancedb]'"
            ) from exc
        warn_on_old_pyarrow()

        self._uri = uri
        self._table_name = table
        self._dimensions = dimensions
        self._consistency = timedelta(seconds=read_consistency_seconds)
        self._db: Any = None
        self._table: Any = None
        self._lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return "lancedb"

    # --- table ---------------------------------------------------------------- #

    def _schema(self) -> Any:
        import pyarrow as pa

        return pa.schema([
            pa.field("id", pa.string()),
            pa.field("scope_key", pa.string()),
            pa.field("memory_id", pa.string()),
            pa.field("user_id", pa.string()),
            pa.field("agent_id", pa.string()),
            pa.field("client_id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), self._dimensions)),
            # JSON, so callers' metadata needs no schema of its own.
            pa.field("metadata", pa.string()),
        ])

    async def _ensure_table(self) -> Any:
        if self._table is not None:
            return self._table
        async with self._lock:
            if self._table is not None:
                return self._table
            import lancedb

            self._db = await lancedb.connect_async(
                self._uri, read_consistency_interval=self._consistency
            )
            try:
                table = await self._db.create_table(
                    self._table_name, schema=self._schema(), exist_ok=True
                )
            except ValueError as exc:
                # An existing table with another schema. Say what differs when
                # it is the usual cause, a different embedding width.
                if "schema" not in str(exc).lower():
                    raise
                existing = await self._db.open_table(self._table_name)
                self._check_width(await existing.schema())
                raise ProviderError(
                    f"LanceDB table {self._table_name!r} at {self._uri} has a different "
                    "schema. Use another table (DREAM_LANCEDB_TABLE).",
                    details={"error": str(exc)[:300]},
                ) from exc
            self._check_width(await table.schema())
            self._table = table
            return table

    def _check_width(self, schema: Any) -> None:
        field = schema.field("vector")
        width = getattr(field.type, "list_size", None)
        if width is not None and width != self._dimensions:
            raise ProviderError(
                f"LanceDB table {self._table_name!r} at {self._uri} holds {width}-dimensional "
                f"vectors but the embedding model returns {self._dimensions}. Use another "
                "table (DREAM_LANCEDB_TABLE) or rebuild the index.",
            )

    # --- writes -------------------------------------------------------------- #

    def _row(self, scope: MemoryScope, record: VectorRecord) -> dict[str, Any]:
        fields = scope_fields(scope)
        return {
            "id": scoped_id(scope, record.memory_id),
            "scope_key": fields["scope_key"],
            "memory_id": record.memory_id,
            "user_id": fields.get("user_id"),
            "agent_id": fields.get("agent_id"),
            "client_id": fields.get("client_id"),
            "vector": [float(x) for x in record.vector],
            "metadata": json.dumps(record.metadata, default=str),
        }

    async def upsert(self, scope: MemoryScope, records: list[VectorRecord]) -> None:
        if not records:
            return
        table = await self._ensure_table()
        await (
            table.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute([self._row(scope, record) for record in records])
        )

    async def update(self, scope: MemoryScope, records: list[VectorRecord]) -> None:
        await self.upsert(scope, records)

    async def delete(self, scope: MemoryScope, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        table = await self._ensure_table()
        # By row id, and row ids carry the scope: this cannot reach another tenant.
        ids = ", ".join(sql_string(scoped_id(scope, m)) for m in memory_ids)
        await table.delete(f"id IN ({ids})")

    # --- reads --------------------------------------------------------------- #

    @staticmethod
    def where(scope: MemoryScope, allowed_ids: set[str] | None = None) -> str:
        clause = f"scope_key = {sql_string(scope.scope_key)}"
        if allowed_ids is not None:
            ids = ", ".join(sql_string(m) for m in sorted(allowed_ids))
            clause += f" AND memory_id IN ({ids})"
        return clause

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

        table = await self._ensure_table()
        metrics.increment(VECTOR_SEARCHES, labels={"provider": "lancedb"})
        with metrics.timer(VECTOR_SEARCH_LATENCY, {"provider": "lancedb"}):
            rows = await (
                table.vector_search([float(x) for x in query_vector])
                .distance_type("cosine")
                # Applied before the nearest-neighbour search, not to its results.
                .where(self.where(scope, allowed_ids))
                .select(["memory_id", "metadata"])
                .limit(top_k)
                .to_list()
            )

        return [
            VectorHit(
                memory_id=row["memory_id"],
                # LanceDB's cosine distance is 1 - similarity.
                score=1.0 - float(row["_distance"]),
                metadata=json.loads(row["metadata"]) if row.get("metadata") else {},
            )
            for row in rows
        ]

    async def count(self, scope: MemoryScope) -> int:
        table = await self._ensure_table()
        return int(await table.count_rows(self.where(scope)))

    async def clear(self, scope: MemoryScope) -> None:
        table = await self._ensure_table()
        await table.delete(self.where(scope))

    # --- lifecycle ------------------------------------------------------------ #

    async def health_check(self) -> bool:
        try:
            await self._ensure_table()
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("lancedb_health_check_failed", error=str(exc)[:200])
            return False

    async def close(self) -> None:
        for handle in (self._table, self._db):
            close = getattr(handle, "close", None)
            if close is not None:
                result = close()
                if asyncio.iscoroutine(result):
                    await result
        self._table = None
        self._db = None
