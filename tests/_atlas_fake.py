"""An in-process stand-in for a MongoDB Atlas deployment with Vector Search.

Just enough of the Motor API for `MongoAtlasVectorStore`, with Atlas's two
behaviours that matter to it:

* `$vectorSearch` scores cosine similarity rescaled to [0, 1] as (1 + cos) / 2,
  and applies the `filter` *before* ranking;
* the search index lags behind writes: a document becomes searchable only
  after `lag` further index reads, the way Atlas syncs asynchronously.

It is not a MongoDB. Real conformance runs need DREAM_TEST_ATLAS_URI.
"""

from __future__ import annotations

import copy
import math
from typing import Any


class _Cursor:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    async def to_list(self, length: int | None = None) -> list[Any]:
        return self._items if length is None else self._items[:length]


def _matches(doc: dict[str, Any], query: dict[str, Any]) -> bool:
    for key, condition in query.items():
        if key == "$and":
            if not all(_matches(doc, part) for part in condition):
                return False
            continue
        value = doc.get(key)
        if isinstance(condition, dict):
            if "$eq" in condition and value != condition["$eq"]:
                return False
            if "$in" in condition and value not in condition["$in"]:
                return False
        elif value != condition:
            return False
    return True


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class FakeAtlasCollection:
    def __init__(self, lag: int = 0) -> None:
        self.docs: dict[str, dict[str, Any]] = {}
        #: What the search index currently sees, and per-id reads until it syncs.
        self.indexed: dict[str, dict[str, Any] | None] = {}
        self._pending: dict[str, int] = {}
        self.lag = lag
        self.search_indexes: list[dict[str, Any]] = []
        self.pipelines: list[list[dict[str, Any]]] = []

    # --- writes ---------------------------------------------------------------- #

    def _changed(self, _id: str) -> None:
        self._pending[_id] = self.lag
        if self.lag == 0:
            self._sync()

    def _sync(self) -> None:
        for _id, remaining in list(self._pending.items()):
            if remaining <= 0:
                doc = self.docs.get(_id)
                self.indexed[_id] = copy.deepcopy(doc) if doc else None
                del self._pending[_id]
            else:
                self._pending[_id] = remaining - 1

    async def bulk_write(self, operations: list[Any], ordered: bool = True) -> None:
        for op in operations:
            doc = copy.deepcopy(op._doc)
            self.docs[doc["_id"]] = doc
            self._changed(doc["_id"])

    async def delete_many(self, query: dict[str, Any]) -> None:
        if "_id" in query:
            ids = query["_id"]["$in"]
        else:
            ids = [_id for _id, doc in self.docs.items() if _matches(doc, query)]
        for _id in ids:
            if self.docs.pop(_id, None) is not None:
                self._changed(_id)

    async def count_documents(self, query: dict[str, Any]) -> int:
        return sum(1 for doc in self.docs.values() if _matches(doc, query))

    # --- search ---------------------------------------------------------------- #

    def list_search_indexes(self, name: str) -> _Cursor:
        return _Cursor([i for i in self.search_indexes if i["name"] == name])

    async def create_search_index(self, model: Any) -> str:
        document = model.document
        self.search_indexes.append({
            "name": document["name"], "type": document.get("type"),
            "latestDefinition": document["definition"], "queryable": True,
            "status": "READY",
        })
        return document["name"]

    def aggregate(self, pipeline: list[dict[str, Any]]) -> _Cursor:
        self.pipelines.append(pipeline)
        self._sync()
        stage = pipeline[0]["$vectorSearch"]
        visible = [d for d in self.indexed.values() if d is not None]
        candidates = [d for d in visible if _matches(d, stage.get("filter", {}))]
        scored = sorted(
            (((1.0 + _cosine(stage["queryVector"], d["embedding"])) / 2.0, d)
             for d in candidates),
            key=lambda pair: pair[0], reverse=True,
        )[: stage["limit"]]
        return _Cursor([
            {"memory_id": d["memory_id"], "metadata": d.get("metadata", {}), "score": s}
            for s, d in scored
        ])


class FakeAtlasDatabase:
    def __init__(self, collections: dict[str, FakeAtlasCollection], lag: int) -> None:
        self._collections = collections
        self._lag = lag

    def __getitem__(self, name: str) -> FakeAtlasCollection:
        return self._collections.setdefault(name, FakeAtlasCollection(self._lag))

    async def create_collection(self, name: str) -> None:
        from pymongo.errors import CollectionInvalid

        if name in self._collections:
            raise CollectionInvalid(f"collection {name} already exists")
        self[name]


class _Admin:
    async def command(self, name: str) -> dict[str, Any]:
        return {"ok": 1}


class FakeAtlasClient:
    def __init__(self, lag: int = 0) -> None:
        self._databases: dict[str, FakeAtlasDatabase] = {}
        self._lag = lag
        self.admin = _Admin()

    def __getitem__(self, name: str) -> FakeAtlasDatabase:
        return self._databases.setdefault(name, FakeAtlasDatabase({}, self._lag))

    def close(self) -> None:
        return None
