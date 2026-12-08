"""Reranking: the provider clients, configuration, and what it does to search.

Hosted rerankers are tested against a fake HTTP server checking what each
service documents (URL, auth, field names, response shape). The search tests
pin the promises that matter more than any one provider: reranking changes
the order, retired memories stay demoted, and a failing reranker never fails
a search unless you ask it to.
"""

from __future__ import annotations

import asyncio
import json
import math

import httpx
import pytest

from memdream.engine.core.config import RetrievalSettings, Settings
from memdream.engine.core.exceptions import ConfigurationError, ProviderError
from memdream.engine.core.shorthand import expand
from memdream.engine.memory.ranker import HybridRanker
from memdream.engine.models.enums import MemoryStatus
from memdream.engine.models.memory import Memory
from memdream.engine.providers.registry import RERANKER_BY_NAME, RERANKERS
from memdream.engine.providers.rerank.base import Reranker, to_unit_interval
from memdream.engine.providers.rerank.factory import build_reranker
from memdream.engine.providers.rerank.http import HTTPReranker
from memdream.engine.providers.rerank.litellm_adapter import LiteLLMReranker
from memdream.engine.providers.rerank.local import LocalCrossEncoderReranker

DOCS = ["the cat sat", "dogs bark loudly", "my dog is called Biscuit"]
HOSTED = [spec for spec in RERANKERS if spec.url]


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #


def test_scores_already_in_unit_range_are_kept():
    assert to_unit_interval([0.1, 0.9, 0.0, 1.0]) == [0.1, 0.9, 0.0, 1.0]


def test_logits_are_squashed_and_keep_their_order():
    scores = to_unit_interval([22.3, -4.0, 3.5])
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores[0] > scores[2] > scores[1]
    assert scores[2] == pytest.approx(1 / (1 + math.exp(-3.5)))


# --------------------------------------------------------------------------- #
# Hosted APIs over the wire
# --------------------------------------------------------------------------- #


def _server(spec_name: str, seen: list[httpx.Request], status: list[int] | None = None):
    statuses = list(status or [])

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if statuses:
            code = statuses.pop(0)
            if code != 200:
                return httpx.Response(code, json={"message": "nope"})
        body = json.loads(request.content)
        # Sorted by relevance, as every service returns them: doc 2, 1, 0.
        ranked = [{"index": 2, "relevance_score": 0.9},
                  {"index": 1, "relevance_score": 0.4},
                  {"index": 0, "relevance_score": 0.1}][: len(body["documents"])]
        if spec_name == "voyage":
            return httpx.Response(200, json={"object": "list", "data": ranked})
        return httpx.Response(200, json={"results": ranked})

    return handle


def _client(spec_name: str, seen, status=None) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(_server(spec_name, seen, status)))


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", HOSTED, ids=lambda s: s.name)
async def test_hosted_reranker_speaks_the_documented_api(spec):
    seen: list[httpx.Request] = []
    reranker = HTTPReranker(spec, api_key="k-test", model=spec.model, client=_client(spec.name, seen))

    scores = await reranker.rerank("what is my dog called", DOCS)

    (request,) = seen
    assert str(request.url) == spec.url
    assert request.headers["authorization"] == "Bearer k-test"
    body = json.loads(request.content)
    assert body["model"] == spec.model
    assert body["query"] == "what is my dog called"
    assert body["documents"] == DOCS
    count_field = "top_k" if spec.name == "voyage" else "top_n"
    assert body[count_field] == len(DOCS)
    if spec.name == "jina":
        assert body["return_documents"] is False
    # Results come back sorted by relevance; scores go back in input order.
    assert scores == [0.1, 0.4, 0.9]


@pytest.mark.asyncio
async def test_jina_results_nested_under_data_are_read():
    spec = RERANKER_BY_NAME["jina"]

    def handle(request):
        return httpx.Response(200, json={"data": {"results": [
            {"index": 1, "relevance_score": 0.7}, {"index": 0, "relevance_score": 0.2}]}})

    reranker = HTTPReranker(spec, api_key="k", model="m",
                            client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    assert await reranker.rerank("q", ["a", "b"]) == [0.2, 0.7]


@pytest.mark.asyncio
async def test_a_response_missing_documents_is_an_error_not_a_zero():
    spec = RERANKER_BY_NAME["cohere"]

    def handle(request):
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.5}]})

    reranker = HTTPReranker(spec, api_key="k", model="m",
                            client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    with pytest.raises(ProviderError, match="1 of 2"):
        await reranker.rerank("q", ["a", "b"])


@pytest.mark.asyncio
async def test_rate_limits_are_retried_and_auth_errors_are_not():
    spec = RERANKER_BY_NAME["cohere"]

    seen: list[httpx.Request] = []
    retried = HTTPReranker(spec, api_key="k", model="m", client=_client("cohere", seen, [429, 200]))
    assert await retried.rerank("q", DOCS) == [0.1, 0.4, 0.9]
    assert len(seen) == 2

    seen = []
    refused = HTTPReranker(spec, api_key="bad", model="m", client=_client("cohere", seen, [401]))
    with pytest.raises(ProviderError, match="HTTP 401"):
        await refused.rerank("q", DOCS)
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_no_documents_means_no_request():
    seen: list[httpx.Request] = []
    reranker = HTTPReranker(RERANKER_BY_NAME["voyage"], api_key="k", model="m",
                            client=_client("voyage", seen))
    assert await reranker.rerank("q", []) == []
    assert seen == []


# --------------------------------------------------------------------------- #
# Local and LiteLLM
# --------------------------------------------------------------------------- #


class _CrossEncoder:
    def __init__(self):
        self.pairs = None

    def predict(self, pairs):
        self.pairs = pairs
        return [-2.0, 0.5, 6.0]  # raw logits, as many cross-encoders return


@pytest.mark.asyncio
async def test_local_cross_encoder_scores_query_document_pairs():
    model = _CrossEncoder()
    reranker = LocalCrossEncoderReranker(model="m", model_object=model)

    scores = await reranker.rerank("q", DOCS)

    assert model.pairs == [("q", d) for d in DOCS]
    assert all(0 <= s <= 1 for s in scores)
    assert scores[2] > scores[1] > scores[0]


class _Result:
    def __init__(self, index, relevance_score):
        self.index, self.relevance_score = index, relevance_score


class _FakeLiteLLM:
    def __init__(self):
        self.kwargs = None

    async def arerank(self, **kwargs):
        self.kwargs = kwargs

        class Response:
            results = [_Result(1, 0.8), _Result(0, 0.3)]

        return Response()


@pytest.mark.asyncio
async def test_litellm_reranker_passes_the_model_through_and_no_key_by_default():
    litellm = _FakeLiteLLM()
    reranker = LiteLLMReranker(model="bedrock/arn:aws:bedrock:x::m:0", litellm=litellm)

    assert await reranker.rerank("q", ["a", "b"]) == [0.3, 0.8]
    assert litellm.kwargs["model"] == "bedrock/arn:aws:bedrock:x::m:0"
    assert litellm.kwargs["top_n"] == 2
    assert "api_key" not in litellm.kwargs


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def _settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_reranking_is_off_by_default():
    assert build_reranker(_settings()) is None


@pytest.mark.parametrize("spec", HOSTED, ids=lambda s: s.name)
def test_a_hosted_reranker_reads_its_own_key(spec, monkeypatch):
    monkeypatch.setenv(spec.key_env, "from-env")
    reranker = build_reranker(_settings(reranker_provider=spec.name))
    assert reranker._headers["Authorization"] == "Bearer from-env"
    assert reranker.model_name == spec.model


@pytest.mark.parametrize("spec", HOSTED, ids=lambda s: s.name)
def test_a_reranker_is_never_sent_the_openai_key(spec, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env to find a key in
    monkeypatch.delenv(spec.key_env, raising=False)
    with pytest.raises(ConfigurationError, match=spec.key_env):
        build_reranker(_settings(reranker_provider=spec.name, openai_api_key="sk-openai"))


def test_the_explicit_key_model_and_url_win(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "from-env")
    reranker = build_reranker(_settings(
        reranker_provider="cohere", reranker_api_key="explicit",
        reranker_model="rerank-v5.0-pro", reranker_base_url="https://proxy.example/rerank",
    ))
    assert reranker._headers["Authorization"] == "Bearer explicit"
    assert reranker.model_name == "rerank-v5.0-pro"
    assert reranker._url == "https://proxy.example/rerank"


def test_litellm_needs_a_model():
    with pytest.raises(ConfigurationError, match="needs a model"):
        build_reranker(_settings(reranker_provider="litellm"))


def test_shorthand():
    assert expand({"rerank": "cohere"}) == {"reranker_provider": "cohere"}
    assert expand({"rerank": "local:BAAI/bge-reranker-v2-m3"}) == {
        "reranker_provider": "local", "reranker_model": "BAAI/bge-reranker-v2-m3"}
    # Model ids with colons survive (Bedrock ARNs).
    assert expand({"rerank": "litellm:bedrock/arn:aws:x::m:0"})["reranker_model"] == \
        "bedrock/arn:aws:x::m:0"
    assert expand({"rerank": False}) == {"reranker_provider": "none"}
    with pytest.raises(ConfigurationError, match="which reranker"):
        expand({"rerank": True})
    with pytest.raises(ConfigurationError, match="Unknown reranker"):
        expand({"rerank": "openai"})


# --------------------------------------------------------------------------- #
# Ranking
# --------------------------------------------------------------------------- #


def _memory(content: str, **kwargs) -> Memory:
    return Memory(client_id="c", bot_id="b", user_id="u", content=content, **kwargs)


def test_rerank_score_replaces_similarity_in_the_weighted_sum():
    ranker = HybridRanker(RetrievalSettings())
    close_but_wrong = _memory("User walks their dog daily.")
    the_answer = _memory("User's dog is called Biscuit.")

    plain = ranker.rank([(close_but_wrong, 0.80), (the_answer, 0.60)])
    reranked = ranker.rank([(close_but_wrong, 0.80), (the_answer, 0.60)],
                           rerank_scores={close_but_wrong.memory_id: 0.2,
                                          the_answer.memory_id: 0.95})

    assert plain[0].memory is close_but_wrong
    assert reranked[0].memory is the_answer
    assert reranked[0].rerank_score == 0.95
    assert reranked[0].semantic_similarity == 0.60  # kept, for explanation
    assert reranked[0].public_dump()["scoreBreakdown"]["rerank"] == 0.95


def test_a_superseded_memory_stays_demoted_however_well_it_reranks():
    ranker = HybridRanker(RetrievalSettings())
    current = _memory("User lives in Bangalore.")
    old = _memory("User lives in Chennai.", status=MemoryStatus.SUPERSEDED)

    ranked = ranker.rank([(current, 0.6), (old, 0.6)],
                         rerank_scores={current.memory_id: 0.5, old.memory_id: 1.0})

    assert ranked[0].memory is current


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #


class _Scripted(Reranker):
    """Scores by keyword, or misbehaves on request."""

    def __init__(self, favourite: str = "", *, fail=False, delay=0.0, short=False):
        self.favourite, self.fail, self.delay, self.short = favourite, fail, delay, short
        self.calls: list[list[str]] = []

    @property
    def name(self):
        return "scripted"

    @property
    def model_name(self):
        return "scripted"

    async def rerank(self, query, documents):
        self.calls.append(list(documents))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise ProviderError("service unavailable")
        scores = [0.99 if self.favourite in d else 0.05 for d in documents]
        return scores[:-1] if self.short else scores


@pytest.fixture
def search_setup(container, store_memory, scope):
    # Every stored memory becomes a candidate, so the reranker decides.
    container.settings.retrieval.similarity_threshold = -1.0

    async def _setup(reranker: Reranker, **settings):
        for key, value in settings.items():
            setattr(container.settings, key, value)
        container.retriever._reranker = reranker
        for text in ["User drinks coffee every morning.", "User's sister lives in Pune.",
                     "User's dog is called Biscuit.", "User plays tennis on Sundays."]:
            await store_memory(text, scope=scope)
        return container.retriever

    return _setup


@pytest.mark.asyncio
async def test_the_reranker_decides_the_order(search_setup, scope):
    retriever = await search_setup(_Scripted("Biscuit"))

    results = await retriever.search(scope, "what is my dog's name?", limit=4)

    assert results[0].memory.content == "User's dog is called Biscuit."
    assert results[0].rerank_score == 0.99


@pytest.mark.asyncio
async def test_only_the_top_candidates_are_reranked(search_setup, scope):
    reranker = _Scripted("Biscuit")
    retriever = await search_setup(reranker, reranker_candidates=2)

    results = await retriever.search(scope, "anything", limit=4)

    assert len(reranker.calls[0]) == 2
    assert len(results) == 2  # the rest are dropped, not mixed in on another scale
    assert all(r.rerank_score is not None for r in results)


@pytest.mark.asyncio
async def test_rerank_false_skips_it_for_one_call(search_setup, scope):
    reranker = _Scripted("Biscuit")
    retriever = await search_setup(reranker)

    results = await retriever.search(scope, "anything", limit=4, rerank=False)

    assert reranker.calls == []
    assert all(r.rerank_score is None for r in results)


@pytest.mark.asyncio
@pytest.mark.parametrize("misbehaviour", [
    {"fail": True}, {"delay": 1.0}, {"short": True},
], ids=["error", "timeout", "wrong-count"])
async def test_a_failing_reranker_falls_back_to_hybrid_ranking(search_setup, scope, misbehaviour):
    reranker = _Scripted("Biscuit", **misbehaviour)
    retriever = await search_setup(reranker, reranker_timeout_seconds=0.05)

    results = await retriever.search(scope, "anything", limit=4)

    assert len(reranker.calls) == 1  # it was asked, and its answer was not used
    assert len(results) == 4
    assert all(r.rerank_score is None for r in results)


@pytest.mark.asyncio
async def test_fail_open_can_be_turned_off(search_setup, scope):
    retriever = await search_setup(_Scripted(fail=True), reranker_fail_open=False)

    with pytest.raises(ProviderError, match="unavailable"):
        await retriever.search(scope, "anything", limit=4)


@pytest.mark.asyncio
async def test_the_sdk_takes_rerank_on_the_constructor_and_per_call():
    from memdream import AsyncMemDream

    mem = AsyncMemDream(user_id="u", llm="fake", embeddings="fake", vector="memory",
                        database="memory", instructions="x", auto_dream=False, rerank="fake")
    try:
        await mem.add("My dog is called Biscuit.")
        reranked = await mem.search("what is my dog called")
        plain = await mem.search("what is my dog called", rerank=False)
        health = await (await mem.start()).health()
    finally:
        await mem.close()

    assert "rerank" in reranked.memories[0].score_breakdown
    assert "rerank" not in plain.memories[0].score_breakdown
    assert health["reranker"] == {"provider": "fake", "model": "word-overlap"}
