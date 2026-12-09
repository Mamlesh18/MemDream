"""Weaviate vector store.

    pip install 'memdream[weaviate]'

Weaviate uses **multi-tenancy** (when enabled) or an indexed filter for
isolation. The multi-tenancy API is the cleanest fit: one class, many tenants,
and queries are scoped to a single tenant — isolation is enforced by the
service, same property Pinecone gets from namespaces.

When multi-tenancy is disabled, every object carries the scope digest and every
query filters on it. `scope_key` is the only value used for isolation; the
readable scope dimensions ride along for operators inspecting the backend by
hand, exactly as in the other filtered stores.

The Weaviate Python client is synchronous, so every call is pushed to a thread.
"""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urlparse

from memdream.engine.core.exceptions import ProviderError
from memdream.engine.core.logging import get_logger
from memdream.engine.core.metrics import VECTOR_SEARCH_LATENCY, VECTOR_SEARCHES, metrics
from memdream.engine.models.scope import MemoryScope
from memdream.engine.providers.vector_store._scope_keys import (
    isolation_fields,
    point_uuid,
    scope_fields,
    scope_key,
)
from memdream.engine.providers.vector_store.base import VectorHit, VectorRecord, VectorStore

logger = get_logger(__name__)

# With a pre-filter, eligible rows may sit below the nearest neighbours.
_OVERFETCH = 4

# Class name used in Weaviate. Must be a valid Weaviate class name (PascalCase, alphanumeric).
_CLASS_NAME = "MemDreamMemory"

#: Properties written from the scope rather than from user metadata. They are
#: not returned in `VectorHit.metadata`, so callers see only their own payload.
_SCOPE_PROPERTIES = frozenset({"memory_id", "scope_key", "client_id", "agent_id", "user_id"})


class WeaviateVectorStore(VectorStore):
    def __init__(
        self,
        *,
        url: str = "http://localhost:8080",
        api_key: str | None = None,
        class_name: str = _CLASS_NAME,
        dimensions: int = 1536,
        timeout: float = 30.0,
        grpc_port: int = 50051,
        use_multi_tenancy: bool = True,
    ) -> None:
        try:
            import importlib.util

            if importlib.util.find_spec("weaviate") is None:
                raise ImportError
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ProviderError(
                "weaviate-client is required. Install with: pip install 'memdream[weaviate]'"
            ) from exc

        self._url = url
        self._api_key = api_key
        self._class_name = class_name
        self._dimensions = dimensions
        self._timeout = timeout
        self._grpc_port = grpc_port
        self._use_multi_tenancy = use_multi_tenancy
        self._client: Any = None
        self._ready = False
        self._schema_lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return "weaviate"

    # --- connection and schema ------------------------------------------------ #

    def _is_cloud_url(self) -> bool:
        """True when the configured URL names a Weaviate Cloud cluster."""
        if not self._url.startswith(("http://", "https://")):
            # WCD cluster URLs are commonly given as a bare hostname.
            return True
        host = (urlparse(self._url).hostname or "").lower()
        return host.endswith(("weaviate.cloud", "weaviate.network"))

    def _connect_sync(self) -> Any:
        """Blocking. Always called via `asyncio.to_thread`."""
        import weaviate
        from weaviate.classes.init import AdditionalConfig, Auth, Timeout

        if self._client is not None and self._client.is_connected():
            return self._client
        if self._client is not None:
            self._client.close()

        additional_config = AdditionalConfig(
            timeout=Timeout(
                init=self._timeout,
                query=self._timeout,
                insert=self._timeout,
            )
        )

        if self._api_key and self._is_cloud_url():
            self._client = weaviate.connect_to_weaviate_cloud(
                cluster_url=self._url,
                auth_credentials=Auth.api_key(self._api_key),
                additional_config=additional_config,
            )
        else:
            # v4 talks HTTP and gRPC on separate ports. Parsing with urlparse
            # keeps https on 443 and tolerates a path in the URL, neither of
            # which the old string splitting handled.
            parsed = urlparse(
                self._url if "://" in self._url else f"http://{self._url}"
            )
            if not parsed.hostname:
                raise ProviderError(f"Weaviate URL has no host: {self._url!r}")

            secure = parsed.scheme == "https"
            http_port = parsed.port or (443 if secure else 8080)
            auth = Auth.api_key(self._api_key) if self._api_key else None
            self._client = weaviate.connect_to_custom(
                http_host=parsed.hostname,
                http_port=http_port,
                http_secure=secure,
                grpc_host=parsed.hostname,
                grpc_port=self._grpc_port,
                grpc_secure=secure,
                auth_credentials=auth,
                additional_config=additional_config,
            )

        return self._client

    def _ensure_schema_sync(self) -> None:
        """Blocking. Always called via `asyncio.to_thread`."""
        import weaviate.classes as wvc
        from weaviate.classes.config import DataType, Property, Tokenization

        client = self._connect_sync()
        if client.collections.exists(self._class_name):
            return

        properties = [
            Property(
                name="memory_id",
                data_type=DataType.TEXT,
                index_filterable=True,
                index_searchable=False,
                tokenization=Tokenization.FIELD,
            ),
            Property(
                name="scope_key",
                data_type=DataType.TEXT,
                index_filterable=True,
                index_searchable=False,
                tokenization=Tokenization.FIELD,
            ),
            Property(
                name="client_id",
                data_type=DataType.TEXT,
                index_filterable=True,
                index_searchable=False,
                tokenization=Tokenization.FIELD,
            ),
            Property(
                name="agent_id",
                data_type=DataType.TEXT,
                index_filterable=True,
                index_searchable=False,
                tokenization=Tokenization.FIELD,
            ),
            Property(
                name="user_id",
                data_type=DataType.TEXT,
                index_filterable=True,
                index_searchable=False,
                tokenization=Tokenization.FIELD,
            ),
        ]

        multi_tenancy_config = (
            wvc.config.Configure.multi_tenancy(enabled=True)
            if self._use_multi_tenancy
            else None
        )

        try:
            client.collections.create(
                name=self._class_name,
                properties=properties,
                vectorizer_config=wvc.config.Configure.Vectorizer.none(),
                vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
                    distance_metric=wvc.config.VectorDistances.COSINE,
                ),
                multi_tenancy_config=multi_tenancy_config,
            )
            logger.info(
                "weaviate_class_created",
                class_name=self._class_name,
                multi_tenancy=self._use_multi_tenancy,
            )
        except Exception as exc:  # noqa: BLE001
            # Another process may have won the race. That is the normal outcome
            # after a first boot with several replicas.
            if "already exists" not in str(exc).lower():
                raise

    async def _ensure_schema(self) -> None:
        """Create the class once, lazily, without holding the event loop."""
        if self._ready:
            return
        async with self._schema_lock:
            if self._ready:
                return
            await asyncio.to_thread(self._ensure_schema_sync)
            self._ready = True

    def _tenant_name(self, scope: MemoryScope) -> str:
        """Generate a deterministic tenant name from scope."""
        return scope_key(scope)

    def _base_collection_sync(self) -> Any:
        return self._client.collections.get(self._class_name)

    def _collection_sync(self, scope: MemoryScope) -> Any:
        """Return the tenant-scoped collection or the shared filtered one."""
        collection = self._base_collection_sync()
        if self._use_multi_tenancy:
            return collection.with_tenant(self._tenant_name(scope))
        return collection

    def _tenant_exists_sync(self, scope: MemoryScope) -> bool:
        if not self._use_multi_tenancy:
            return True
        return bool(self._base_collection_sync().tenants.exists(self._tenant_name(scope)))

    def _ensure_tenant_sync(self, scope: MemoryScope) -> None:
        """Create a tenant before its first write; reads still tolerate absence."""
        if not self._use_multi_tenancy:
            return

        from weaviate.classes.tenants import Tenant

        collection = self._base_collection_sync()
        tenant = self._tenant_name(scope)
        if collection.tenants.exists(tenant):
            return
        try:
            collection.tenants.create(Tenant(name=tenant))
        except Exception as exc:  # noqa: BLE001
            if "already exists" not in str(exc).lower():
                raise

    @staticmethod
    def _scope_filter(scope: MemoryScope, allowed_ids: set[str] | None = None) -> Any:
        """Build the isolation filter used outside multi-tenancy mode."""
        import weaviate.classes as wvc

        filters = [
            wvc.query.Filter.by_property(key).equal(value)
            for key, value in isolation_fields(scope).items()
        ]
        if allowed_ids is not None:
            filters.append(
                wvc.query.Filter.by_property("memory_id").contains_any(sorted(allowed_ids))
            )
        return wvc.query.Filter.all_of(filters)

    @staticmethod
    def _allowed_ids_filter(allowed_ids: set[str]) -> Any:
        import weaviate.classes as wvc

        return wvc.query.Filter.by_property("memory_id").contains_any(sorted(allowed_ids))

    @staticmethod
    def _properties(scope: MemoryScope, record: VectorRecord) -> dict[str, Any]:
        # Metadata first: a payload property must never be able to overwrite the
        # memory id or the values that enforce tenant isolation.
        return {
            **record.metadata,
            **scope_fields(scope),
            "memory_id": record.memory_id,
        }

    # --- writes -------------------------------------------------------------- #

    async def upsert(self, scope: MemoryScope, records: list[VectorRecord]) -> None:
        if not records:
            return
        await self._ensure_schema()

        import weaviate.classes as wvc

        def _batch_insert() -> None:
            if self._use_multi_tenancy:
                self._ensure_tenant_sync(scope)
            collection = self._collection_sync(scope)
            result = collection.data.insert_many(
                [
                    wvc.data.DataObject(
                        uuid=point_uuid(scope, record.memory_id),
                        properties=self._properties(scope, record),
                        vector=list(record.vector),
                    )
                    for record in records
                ]
            )
            if result.has_errors:
                messages = "; ".join(error.message for error in result.errors.values())
                raise ProviderError(f"Weaviate rejected vectors: {messages}")

        await asyncio.to_thread(_batch_insert)

    async def update(self, scope: MemoryScope, records: list[VectorRecord]) -> None:
        await self.upsert(scope, records)

    async def delete(self, scope: MemoryScope, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        await self._ensure_schema()

        def _delete() -> None:
            if not self._tenant_exists_sync(scope):
                return
            collection = self._collection_sync(scope)
            for memory_id in memory_ids:
                uuid = point_uuid(scope, memory_id)
                try:
                    collection.data.delete_by_id(uuid)
                except Exception as exc:  # noqa: BLE001
                    if "not found" not in str(exc).lower():
                        raise

        await asyncio.to_thread(_delete)

    # --- reads --------------------------------------------------------------- #

    async def search(
        self,
        scope: MemoryScope,
        query_vector: list[float],
        top_k: int = 10,
        allowed_ids: set[str] | None = None,
    ) -> list[VectorHit]:
        if not query_vector or top_k <= 0:
            return []
        if allowed_ids is not None and not allowed_ids:
            return []

        await self._ensure_schema()
        metrics.increment(VECTOR_SEARCHES, labels={"provider": "weaviate"})

        import weaviate.classes as wvc

        def _search() -> Any:
            base = self._base_collection_sync()
            if self._use_multi_tenancy:
                tenant = self._tenant_name(scope)
                if not base.tenants.exists(tenant):
                    # No writes for this scope yet, so there is nothing to find.
                    return None
                collection = base.with_tenant(tenant)
                filters = (
                    self._allowed_ids_filter(allowed_ids)
                    if allowed_ids is not None
                    else None
                )
            else:
                collection = base
                filters = self._scope_filter(scope, allowed_ids)

            return collection.query.near_vector(
                near_vector=list(query_vector),
                limit=top_k if allowed_ids is None else top_k * _OVERFETCH,
                filters=filters,
                return_metadata=wvc.query.MetadataQuery(distance=True),
            )

        with metrics.timer(VECTOR_SEARCH_LATENCY, {"provider": "weaviate"}):
            response = await asyncio.to_thread(_search)

        if response is None:
            return []

        hits: list[VectorHit] = []
        for obj in response.objects:
            props = obj.properties or {}
            memory_id = props.get("memory_id")
            if not memory_id:
                continue
            distance = obj.metadata.distance if obj.metadata else 1.0
            hits.append(
                VectorHit(
                    memory_id=memory_id,
                    score=1.0 - distance,
                    metadata={
                        k: v for k, v in props.items() if k not in _SCOPE_PROPERTIES
                    },
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    async def count(self, scope: MemoryScope) -> int:
        await self._ensure_schema()

        def _count() -> int:
            if self._use_multi_tenancy:
                base = self._base_collection_sync()
                tenant = self._tenant_name(scope)
                if not base.tenants.exists(tenant):
                    return 0
                collection = base.with_tenant(tenant)
                result = collection.aggregate.over_all(total_count=True)
            else:
                collection = self._base_collection_sync()
                result = collection.aggregate.over_all(
                    filters=self._scope_filter(scope),
                    total_count=True,
                )
            return int(result.total_count)

        return await asyncio.to_thread(_count)

    async def clear(self, scope: MemoryScope) -> None:
        await self._ensure_schema()

        def _clear() -> None:
            if self._use_multi_tenancy:
                base = self._base_collection_sync()
                tenant = self._tenant_name(scope)
                if not base.tenants.exists(tenant):
                    return
                try:
                    base.tenants.remove(tenant)
                except Exception as exc:  # noqa: BLE001
                    if "not found" not in str(exc).lower():
                        raise
            else:
                collection = self._base_collection_sync()
                collection.data.delete_many(where=self._scope_filter(scope))

        await asyncio.to_thread(_clear)

    # --- lifecycle ------------------------------------------------------------ #

    async def health_check(self) -> bool:
        def _check() -> bool:
            # The client connects lazily, so connect here rather than reporting
            # a fresh process unhealthy until its first read or write.
            client = self._connect_sync()
            return bool(client.is_connected())

        try:
            return await asyncio.to_thread(_check)
        except Exception as exc:  # noqa: BLE001
            logger.warning("weaviate_health_check_failed", error=str(exc)[:200])
            return False

    async def close(self) -> None:
        def _close() -> None:
            if self._client is not None:
                self._client.close()
                self._client = None

        await asyncio.to_thread(_close)
        self._ready = False
