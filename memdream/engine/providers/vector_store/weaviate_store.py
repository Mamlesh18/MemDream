"""Weaviate vector store.

    pip install 'memdream[weaviate]'

Weaviate uses **multi-tenancy** (when enabled) or a class-per-tenant approach for
isolation. The multi-tenancy API is the cleanest fit: one class, many tenants,
and queries are scoped to a single tenant — isolation is enforced by the
service, same property Pinecone gets from namespaces.

When multi-tenancy is not available, we fall back to a tenant-filtered class
per scope, using the same `_scope_keys` utilities the other stores use.

The Weaviate Python client is async-native.
"""

from __future__ import annotations

import contextlib
from typing import Any

from memdream.engine.core.exceptions import ProviderError
from memdream.engine.core.logging import get_logger
from memdream.engine.core.metrics import VECTOR_SEARCH_LATENCY, VECTOR_SEARCHES, metrics
from memdream.engine.models.scope import MemoryScope
from memdream.engine.providers.vector_store._scope_keys import point_uuid, scope_fields, scope_key
from memdream.engine.providers.vector_store.base import VectorHit, VectorRecord, VectorStore

logger = get_logger(__name__)

# With a pre-filter, eligible rows may sit below the nearest neighbours.
_OVERFETCH = 4

# Class name used in Weaviate. Must be a valid Weaviate class name (PascalCase, alphanumeric).
_CLASS_NAME = "MemDreamMemory"


class WeaviateVectorStore(VectorStore):
    def __init__(
        self,
        *,
        url: str = "http://localhost:8080",
        api_key: str | None = None,
        class_name: str = _CLASS_NAME,
        dimensions: int = 1536,
        timeout: float = 30.0,
        use_multi_tenancy: bool = True,
    ) -> None:
        try:
            import weaviate
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ProviderError(
                "weaviate-client is required. Install with: pip install 'memdream[weaviate]'"
            ) from exc

        self._url = url
        self._api_key = api_key
        self._class_name = class_name
        self._dimensions = dimensions
        self._timeout = timeout
        self._use_multi_tenancy = use_multi_tenancy
        self._client: Any = None
        self._ready = False

    @property
    def name(self) -> str:
        return "weaviate"

    # --- schema ------------------------------------------------------------- #

    async def _ensure_schema(self) -> None:
        """Create the class and tenant isolation once, lazily."""
        if self._ready:
            return

        import weaviate
        import weaviate.classes as wvc
        from weaviate.classes.config import Property, DataType

        if self._client is None:
            auth = weaviate.auth.AuthApiKey(self._api_key) if self._api_key else None
            # Parse URL
            url_clean = self._url.replace("http://", "").replace("https://", "")
            if ":" in url_clean:
                host, port_str = url_clean.split(":")
                port = int(port_str)
            else:
                host = url_clean
                port = 8080
            http_secure = self._url.startswith("https")
            self._client = weaviate.connect_to_custom(
                http_host=host,
                http_port=port,
                http_secure=http_secure,
                auth_credentials=auth,
            )

        if not self._client.is_connected():
            self._client.connect()

        collection_exists = self._client.collections.exists(self._class_name)

        if not collection_exists:
            properties = [
                Property(name="memory_id", data_type=DataType.TEXT, index_filterable=True, index_searchable=False),
                Property(name="client_id", data_type=DataType.TEXT, index_filterable=True, index_searchable=False),
                Property(name="bot_id", data_type=DataType.TEXT, index_filterable=True, index_searchable=False),
                Property(name="user_id", data_type=DataType.TEXT, index_filterable=True, index_searchable=False),
            ]

            multi_tenancy_config = wvc.config.Configure.multi_tenancy(enabled=self._use_multi_tenancy) if self._use_multi_tenancy else None

            self._client.collections.create(
                name=self._class_name,
                properties=properties,
                vectorizer_config=wvc.config.Configure.Vectorizer.none(),
                vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
                    distance_metric=wvc.config.VectorDistances.COSINE,
                ),
                multi_tenancy_config=multi_tenancy_config,
            )
            logger.info("weaviate_class_created", class_name=self._class_name, multi_tenancy=self._use_multi_tenancy)

        self._ready = True

    def _tenant_name(self, scope: MemoryScope) -> str:
        """Generate a deterministic tenant name from scope."""
        return scope_key(scope)

    def _scope_filter(self, scope: MemoryScope, allowed_ids: set[str] | None = None) -> Any:
        """Build a Weaviate filter for non-multi-tenancy mode."""
        import weaviate.classes as wvc

        filters = [
            wvc.query.Filter.by_property("client_id").equal(scope.client_id),
            wvc.query.Filter.by_property("bot_id").equal(scope.bot_id),
            wvc.query.Filter.by_property("user_id").equal(scope.user_id),
        ]
        if allowed_ids is not None:
            filters.append(wvc.query.Filter.by_property("memory_id").contains_any(sorted(allowed_ids)))

        if len(filters) == 1:
            return filters[0]
        return wvc.query.Filter.all_of(filters)

    # --- writes -------------------------------------------------------------- #

    async def upsert(self, scope: MemoryScope, records: list[VectorRecord]) -> None:
        if not records:
            return
        await self._ensure_schema()

        import weaviate.classes as wvc
        import asyncio

        if self._use_multi_tenancy:
            tenant = self._tenant_name(scope)
            collection = self._client.collections.get(self._class_name).with_tenant(tenant)

            objects = [
                wvc.data.DataObject(
                    uuid=point_uuid(scope, record.memory_id),
                    properties={
                        "memory_id": record.memory_id,
                        **scope_fields(scope),
                        **record.metadata,
                    },
                    vector=list(record.vector),
                )
                for record in records
            ]

            def _batch_insert() -> None:
                collection.data.insert_many(objects)

            await asyncio.to_thread(_batch_insert)
        else:
            collection = self._client.collections.get(self._class_name)

            objects = [
                wvc.data.DataObject(
                    uuid=point_uuid(scope, record.memory_id),
                    properties={
                        "memory_id": record.memory_id,
                        **scope_fields(scope),
                        **record.metadata,
                    },
                    vector=list(record.vector),
                )
                for record in records
            ]

            def _batch_insert() -> None:
                collection.data.insert_many(objects)

            await asyncio.to_thread(_batch_insert)

    async def update(self, scope: MemoryScope, records: list[VectorRecord]) -> None:
        await self.upsert(scope, records)

    async def delete(self, scope: MemoryScope, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        await self._ensure_schema()

        import asyncio

        if self._use_multi_tenancy:
            tenant = self._tenant_name(scope)
            collection = self._client.collections.get(self._class_name).with_tenant(tenant)

            def _delete() -> None:
                for memory_id in memory_ids:
                    uuid = point_uuid(scope, memory_id)
                    try:
                        collection.data.delete_by_id(uuid)
                    except Exception as exc:  # noqa: BLE001
                        if "not found" not in str(exc).lower():
                            raise

            await asyncio.to_thread(_delete)
        else:
            collection = self._client.collections.get(self._class_name)

            def _delete() -> None:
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

        import asyncio
        import weaviate.classes as wvc

        if self._use_multi_tenancy:
            tenant = self._tenant_name(scope)
            collection = self._client.collections.get(self._class_name).with_tenant(tenant)

            def _search() -> Any:
                return collection.query.near_vector(
                    near_vector=query_vector,
                    limit=top_k,
                    return_metadata=wvc.query.MetadataQuery(distance=True),
                    return_properties=["memory_id"],
                )

            with metrics.timer(VECTOR_SEARCH_LATENCY, {"provider": "weaviate"}):
                response = await asyncio.to_thread(_search)
        else:
            collection = self._client.collections.get(self._class_name)

            def _search() -> Any:
                return collection.query.near_vector(
                    near_vector=query_vector,
                    limit=top_k if allowed_ids is None else top_k * _OVERFETCH,
                    filters=self._scope_filter(scope, allowed_ids),
                    return_metadata=wvc.query.MetadataQuery(distance=True),
                    return_properties=["memory_id", "client_id", "bot_id", "user_id"],
                )

            with metrics.timer(VECTOR_SEARCH_LATENCY, {"provider": "weaviate"}):
                response = await asyncio.to_thread(_search)

        hits: list[VectorHit] = []
        for obj in response.objects:
            props = obj.properties or {}
            memory_id = props.get("memory_id")
            if not memory_id:
                continue
            distance = obj.metadata.distance if obj.metadata else 1.0
            score = 1.0 - distance
            hits.append(
                VectorHit(
                    memory_id=memory_id,
                    score=score,
                    metadata={
                        k: v
                        for k, v in props.items()
                        if k not in ("client_id", "bot_id", "user_id", "memory_id")
                    },
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    async def count(self, scope: MemoryScope) -> int:
        await self._ensure_schema()

        import asyncio

        if self._use_multi_tenancy:
            tenant = self._tenant_name(scope)
            collection = self._client.collections.get(self._class_name).with_tenant(tenant)

            def _count() -> int:
                return len(list(collection.iterator()))

            return await asyncio.to_thread(_count)
        else:
            collection = self._client.collections.get(self._class_name)

            def _count() -> int:
                result = collection.aggregate.over_all(
                    filters=self._scope_filter(scope),
                    total_count=True,
                )
                return int(result.total_count)

            return await asyncio.to_thread(_count)

    async def clear(self, scope: MemoryScope) -> None:
        await self._ensure_schema()

        import asyncio

        if self._use_multi_tenancy:
            tenant = self._tenant_name(scope)
            collection = self._client.collections.get(self._class_name)

            def _clear() -> None:
                try:
                    collection.tenants.remove(tenant)
                except Exception as exc:  # noqa: BLE001
                    if "not found" not in str(exc).lower():
                        raise

            await asyncio.to_thread(_clear)
        else:
            collection = self._client.collections.get(self._class_name)

            def _clear() -> None:
                collection.data.delete_many(where=self._scope_filter(scope))

            await asyncio.to_thread(_clear)

    # --- lifecycle ------------------------------------------------------------ #

    async def health_check(self) -> bool:
        try:
            if self._client is None or not self._client.is_connected():
                return False
            self._client.collections.list_all()
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("weaviate_health_check_failed", error=str(exc)[:200])
            return False

    async def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        self._ready = False