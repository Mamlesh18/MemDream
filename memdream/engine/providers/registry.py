"""Every provider MemDream can use, in one table.

Adding a provider used to mean editing four places — the settings `Literal`,
the shorthand map, the factory and the preset table — and the docs by hand. A
provider added to three of them was selectable but broken, or working but
undocumented. Now each provider is **one entry below**, and everything else is
derived from it:

* `DREAM_LLM_PROVIDER` / `DREAM_EMBEDDING_PROVIDER` / `DREAM_VECTOR_PROVIDER`
  accept exactly the names here;
* the SDK shorthand (`llm="groq:llama-3.3-70b-versatile"`) knows which setting
  each provider's model goes in;
* the factories dispatch on `adapter`;
* `docs/providers.md` is generated from this table, and a test fails when the
  committed file is stale (`python -m scripts.gen_providers` rewrites it).

Most chat and embedding services speak the OpenAI wire format, so they share
the `openai` adapter and differ only in URL, default model and key variable.
Services that do not (Gemini, Anthropic, Azure) have their own adapter.

**API keys.** A named third-party service reads only its own variable
(`GROQ_API_KEY`), or the explicit `DREAM_LLM_API_KEY` /
`DREAM_EMBEDDING_API_KEY`. It never falls back to `OPENAI_API_KEY`: that would
send an OpenAI key to another company's server.

This module imports nothing from the rest of MemDream, so settings can build
their `Literal` types from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Adapter = Literal["openai", "azure_openai", "gemini", "anthropic", "litellm", "fake"]


@dataclass(frozen=True)
class Chat:
    #: A starting point, not a guarantee: model names change often. Every
    #: provider lets you name another (`llm="groq:<model>"`).
    model: str
    #: Whether the endpoint is known to accept `response_format: json_object`.
    #: When it is not, MemDream skips the request rather than retrying.
    json_mode: bool = True
    #: The service fixes temperature itself and rejects any other value (Kimi
    #: K3), so MemDream must not send one.
    fixed_sampling: bool = False
    #: The request field for the output limit. OpenAI's reasoning models
    #: reject "max_tokens"; others are negotiated at runtime if they do too.
    token_param: str = "max_tokens"


@dataclass(frozen=True)
class Embeddings:
    model: str
    dimensions: int
    #: Only some models accept an explicit output width.
    send_dimensions: bool = False


@dataclass(frozen=True)
class Provider:
    name: str
    label: str
    adapter: Adapter
    base_url: str = ""
    #: The service's conventional key variable.
    key_env: str | None = None
    requires_key: bool = True
    chat: Chat | None = None
    embeddings: Embeddings | None = None
    #: `pip install "memdream[<extra>]"`, when it needs more than the base install.
    extra: str | None = None
    website: str = ""
    #: True once someone has run it against the real service, not only offline.
    verified: bool = False
    note: str = ""


PROVIDERS: tuple[Provider, ...] = (
    Provider(
        name="openai",
        label="OpenAI",
        adapter="openai",
        base_url="https://api.openai.com/v1",
        key_env="OPENAI_API_KEY",
        # gpt-4o-mini shuts down 2027-01-14; OpenAI names gpt-6-luna as its
        # replacement (cheaper: $0.10/$0.50 per 1M tokens).
        chat=Chat("gpt-6-luna", token_param="max_completion_tokens"),
        embeddings=Embeddings("text-embedding-3-small", 1536, send_dimensions=True),
        website="https://platform.openai.com",
        verified=True,
    ),
    Provider(
        name="azure_openai",
        label="Azure OpenAI",
        adapter="azure_openai",
        key_env="AZURE_OPENAI_API_KEY",
        chat=Chat("gpt-4o-mini"),
        embeddings=Embeddings("text-embedding-3-small", 1536, send_dimensions=True),
        website="https://learn.microsoft.com/azure/ai-services/openai/",
        verified=True,
        note="Models are deployment names; also set AZURE_OPENAI_ENDPOINT.",
    ),
    Provider(
        name="anthropic",
        label="Anthropic",
        adapter="anthropic",
        key_env="ANTHROPIC_API_KEY",
        chat=Chat("claude-opus-5-5"),
        extra="anthropic",
        website="https://console.anthropic.com",
        note="Chat only: pair with another provider for embeddings. "
        "`claude-sonnet-5-5` or `claude-haiku-5-5` for lower cost.",
    ),
    Provider(
        name="gemini",
        label="Google Gemini",
        adapter="gemini",
        key_env="GEMINI_API_KEY",
        # gemini-2.0-flash was shut down 2026-06-01.
        chat=Chat("gemini-3.6-flash"),
        embeddings=Embeddings("gemini-embedding-001", 768),
        extra="gemini",
        website="https://aistudio.google.com",
        note="GOOGLE_API_KEY is read too.",
    ),
    Provider(
        name="ollama",
        label="Ollama",
        adapter="openai",
        base_url="http://localhost:11434/v1",
        requires_key=False,
        chat=Chat("llama3.2"),
        embeddings=Embeddings("nomic-embed-text", 768),
        website="https://ollama.com",
        note="Runs locally: no key, no per-token cost.",
    ),
    Provider(
        name="together",
        label="Together AI",
        adapter="openai",
        base_url="https://api.together.xyz/v1",
        key_env="TOGETHER_API_KEY",
        chat=Chat("meta-llama/Llama-3.3-70B-Instruct-Turbo"),
        embeddings=Embeddings("BAAI/bge-base-en-v1.5", 768),
        website="https://www.together.ai",
    ),
    Provider(
        name="jina",
        label="Jina AI",
        adapter="openai",
        base_url="https://api.jina.ai/v1",
        key_env="JINA_API_KEY",
        embeddings=Embeddings("jina-embeddings-v3", 1024),
        website="https://jina.ai/embeddings/",
        verified=True,
        note="Uses generic embeddings for both memories and queries.",
    ),
    Provider(
        name="fireworks",
        label="Fireworks AI",
        adapter="openai",
        base_url="https://api.fireworks.ai/inference/v1",
        key_env="FIREWORKS_API_KEY",
        chat=Chat("accounts/fireworks/models/llama-v3p3-70b-instruct"),
        website="https://fireworks.ai",
    ),
    Provider(
        name="openrouter",
        label="OpenRouter",
        adapter="openai",
        base_url="https://openrouter.ai/api/v1",
        key_env="OPENROUTER_API_KEY",
        chat=Chat("openai/gpt-6-luna"),
        website="https://openrouter.ai",
        note="One key for hundreds of models: name any as `openrouter:<vendor>/<model>`.",
    ),
    Provider(
        name="groq",
        label="Groq",
        adapter="openai",
        base_url="https://api.groq.com/openai/v1",
        key_env="GROQ_API_KEY",
        chat=Chat("llama-3.3-70b-versatile"),
        website="https://console.groq.com",
    ),
    Provider(
        name="perplexity",
        label="Perplexity (Sonar)",
        adapter="openai",
        base_url="https://api.perplexity.ai",
        key_env="PERPLEXITY_API_KEY",
        chat=Chat("sonar"),
        website="https://docs.perplexity.ai/docs/agent-api/migrate-from-sonar/how-to",
        note="Use Sonar for web-grounded answers. For low-cost structured calls, "
        "choose a model without web search.",
    ),
    Provider(
        name="qwen",
        label="Alibaba Cloud Model Studio (Qwen)",
        adapter="openai",
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        key_env="DASHSCOPE_API_KEY",
        chat=Chat("qwen-plus"),
        website="https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope",
        note="For China-region keys use `llm=\"openai_compatible:qwen-plus\"`, "
        "set `DREAM_OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1` "
        "and `DREAM_LLM_API_KEY` to your China-region key; "
        "model availability and thinking-mode parameter support vary by region.",
    ),
    Provider(
        name="deepseek",
        label="DeepSeek",
        adapter="openai",
        base_url="https://api.deepseek.com",
        key_env="DEEPSEEK_API_KEY",
        chat=Chat("deepseek-flash"),
        website="https://api-docs.deepseek.com",
        note="`deepseek-v4-pro` for the larger model.",
    ),
    Provider(
        name="mistral",
        label="Mistral AI",
        adapter="openai",
        base_url="https://api.mistral.ai/v1",
        key_env="MISTRAL_API_KEY",
        chat=Chat("mistral-small-latest"),
        embeddings=Embeddings("mistral-embed", 1024),
        website="https://console.mistral.ai",
    ),
    Provider(
        name="moonshot",
        label="Moonshot AI (Kimi)",
        adapter="openai",
        base_url="https://api.moonshot.ai/v1",
        key_env="MOONSHOT_API_KEY",
        chat=Chat("kimi-k3.1-pro", fixed_sampling=True),
        website="https://platform.kimi.ai",
        note="K3 models fix temperature at 1.0, so MemDream sends none; "
        "DREAM_LLM__TEMPERATURE has no effect here.",
    ),
    Provider(
        name="xai",
        label="xAI (Grok)",
        adapter="openai",
        base_url="https://api.x.ai/v1",
        key_env="XAI_API_KEY",
        chat=Chat("grok-4.3"),
        website="https://console.x.ai",
        note="`grok-4.7` for the most capable model.",
    ),
    Provider(
        name="cerebras",
        label="Cerebras",
        adapter="openai",
        base_url="https://api.cerebras.ai/v1",
        key_env="CEREBRAS_API_KEY",
        chat=Chat("gpt-oss-120b"),
        website="https://cloud.cerebras.ai",
    ),
    Provider(
        name="deepinfra",
        label="DeepInfra",
        adapter="openai",
        base_url="https://api.deepinfra.com/v1/openai",
        key_env="DEEPINFRA_API_KEY",
        chat=Chat(""),
        embeddings=Embeddings("BAAI/bge-large-en-v1.5", 1024),
        website="https://deepinfra.com",
        note="Name a chat model: `deepinfra:<org>/<model>`.",
    ),
    Provider(
        name="sambanova",
        label="SambaNova",
        adapter="openai",
        base_url="https://api.sambanova.ai/v1",
        key_env="SAMBANOVA_API_KEY",
        chat=Chat(""),
        website="https://cloud.sambanova.ai",
        note="Name a model: `sambanova:<model>`.",
    ),
    Provider(
        name="huggingface",
        label="Hugging Face Inference Providers",
        adapter="openai",
        base_url="https://router.huggingface.co/v1",
        key_env="HF_TOKEN",
        chat=Chat("", json_mode=False),
        website="https://huggingface.co/docs/inference-providers",
        note="Name a model, optionally pinned to a provider: "
        "`huggingface:<org>/<model>[:<provider>]`.",
    ),
    Provider(
        name="lmstudio",
        label="LM Studio",
        adapter="openai",
        base_url="http://localhost:1234/v1",
        requires_key=False,
        chat=Chat("", json_mode=False),
        embeddings=Embeddings("", 0),
        website="https://lmstudio.ai",
        note="Runs locally. Name the loaded model; for embeddings give its width: "
        "`lmstudio:<model>:<dimensions>`.",
    ),
    Provider(
        name="vllm",
        label="vLLM",
        adapter="openai",
        base_url="http://localhost:8000/v1",
        key_env="VLLM_API_KEY",
        requires_key=False,
        chat=Chat(""),
        embeddings=Embeddings("", 0),
        website="https://docs.vllm.ai",
        note="Self-hosted. Name the served model; for embeddings give its width. "
        "VLLM_API_KEY is sent if the server was started with --api-key.",
    ),
    Provider(
        name="litellm",
        label="LiteLLM (Bedrock, Vertex AI, Cohere, Voyage, 100+ more)",
        adapter="litellm",
        requires_key=False,
        extra="litellm",
        chat=Chat(""),
        embeddings=Embeddings("", 0),
        website="https://docs.litellm.ai/docs/providers",
        note="Name the model as LiteLLM does: `litellm:bedrock/<model-id>`, "
        "`litellm:vertex_ai/gemini-3.6-flash`, `litellm:cohere/<model>`. Credentials are "
        "read by LiteLLM from each service's usual variables (AWS_*, COHERE_API_KEY, ...). "
        "Embeddings also need their width: `litellm:<model>:<dimensions>`.",
    ),
    Provider(
        name="openai_compatible",
        label="Any OpenAI-compatible endpoint",
        adapter="openai",
        requires_key=False,
        chat=Chat(""),
        embeddings=Embeddings("", 1536, send_dimensions=True),
        note="Bring your own: set DREAM_OPENAI_BASE_URL and a model. "
        "OPENAI_API_KEY or DREAM_LLM_API_KEY is sent if set.",
    ),
    Provider(
        name="fake",
        label="Offline fake",
        adapter="fake",
        requires_key=False,
        chat=Chat("fake"),
        embeddings=Embeddings("fake", 256),
        note="Deterministic heuristics for tests and demos. No network.",
    ),
)

BY_NAME: dict[str, Provider] = {provider.name: provider for provider in PROVIDERS}

LLM_PROVIDERS: tuple[str, ...] = tuple(p.name for p in PROVIDERS if p.chat is not None)
EMBEDDING_PROVIDERS: tuple[str, ...] = tuple(
    p.name for p in PROVIDERS if p.embeddings is not None
)

#: Which settings field holds the model name, per adapter.
CHAT_MODEL_FIELD: dict[str, str] = {
    "openai": "openai_chat_model",
    "azure_openai": "azure_openai_chat_deployment",
    "gemini": "gemini_chat_model",
    "anthropic": "anthropic_model",
    "litellm": "litellm_chat_model",
    "fake": "",
}
EMBEDDING_MODEL_FIELD: dict[str, str] = {
    "openai": "openai_embedding_model",
    "azure_openai": "azure_openai_embedding_deployment",
    "gemini": "gemini_embedding_model",
    "litellm": "litellm_embedding_model",
    "fake": "",
}
EMBEDDING_DIMENSION_FIELD: dict[str, str] = {
    "openai": "openai_embedding_dimensions",
    "azure_openai": "azure_openai_embedding_dimensions",
    "gemini": "gemini_embedding_dimensions",
    "litellm": "litellm_embedding_dimensions",
    "fake": "",
}


def get(name: str) -> Provider:
    try:
        return BY_NAME[name]
    except KeyError:
        raise KeyError(f"Unknown provider {name!r}") from None


def chat_only_message(name: str) -> str | None:
    """Why `name` cannot be an embedding provider, or None if it can."""
    provider = BY_NAME.get(name)
    if provider is None or provider.embeddings is not None:
        return None
    with_embeddings = ", ".join(EMBEDDING_PROVIDERS[:-1])
    return (
        f"{provider.label} does not offer embeddings through MemDream. Set "
        f"DREAM_EMBEDDING_PROVIDER to one of {with_embeddings} — it does not have to "
        "match your LLM provider."
    )


# --------------------------------------------------------------------------- #
# Vector stores
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class VectorStoreSpec:
    name: str
    label: str
    #: Where `vector="<name>:<target>"` puts the target, or "" if it takes none.
    target_field: str = ""
    extra: str | None = None
    #: How one user's vectors are kept apart from another's.
    isolation: str = ""
    website: str = ""


VECTOR_STORES: tuple[VectorStoreSpec, ...] = (
    VectorStoreSpec("faiss", "FAISS", "faiss_path",
                    isolation="one index file per scope", website="https://faiss.ai"),
    VectorStoreSpec("memory", "In-memory", "",
                    isolation="one partition per scope; gone when the process exits"),
    VectorStoreSpec("qdrant", "Qdrant", "qdrant_url", extra="qdrant",
                    isolation="indexed scope payload filter", website="https://qdrant.tech"),
    VectorStoreSpec("lancedb", "LanceDB", "lancedb_uri", extra="lancedb",
                    isolation="scope_key pre-filter; scope-prefixed row ids",
                    website="https://lancedb.com"),
    VectorStoreSpec("mongodb_atlas", "MongoDB Atlas Vector Search", "atlas_vector_uri",
                    isolation="scope_key pre-filter in the index; scope-prefixed ids",
                    website="https://www.mongodb.com/docs/atlas/atlas-vector-search/"),
    VectorStoreSpec("pgvector", "pgvector", "postgres_dsn", extra="pgvector",
                    isolation="scope in the primary key, filtered first",
                    website="https://github.com/pgvector/pgvector"),
    VectorStoreSpec("chroma", "Chroma", "chroma_path", extra="chroma",
                    isolation="scope filter in one collection", website="https://www.trychroma.com"),
    VectorStoreSpec("pinecone", "Pinecone", "", extra="pinecone",
                    isolation="one namespace per scope", website="https://www.pinecone.io"),
    VectorStoreSpec("milvus", "Milvus", "", extra="milvus",
                    isolation="scope filter", website="https://milvus.io"),
    VectorStoreSpec("azure_search", "Azure AI Search", "", extra="azure-search",
                    isolation="scope-prefixed ids and filter",
                    website="https://learn.microsoft.com/azure/search/"),
)

VECTOR_BY_NAME: dict[str, VectorStoreSpec] = {spec.name: spec for spec in VECTOR_STORES}
VECTOR_PROVIDERS: tuple[str, ...] = tuple(spec.name for spec in VECTOR_STORES)
VECTOR_TARGET_FIELD: dict[str, str] = {spec.name: spec.target_field for spec in VECTOR_STORES}


# --------------------------------------------------------------------------- #
# Rerankers
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RerankerSpec:
    name: str
    label: str
    #: Default model. Empty means the user must name one.
    model: str = ""
    #: The service's rerank endpoint, for hosted APIs.
    url: str = ""
    #: The service's own key variable. Never OPENAI_API_KEY.
    key_env: str = ""
    extra: str | None = None
    website: str = ""
    note: str = ""


RERANKERS: tuple[RerankerSpec, ...] = (
    RerankerSpec("cohere", "Cohere", "rerank-v5.0-fast",
                 url="https://api.cohere.com/v2/rerank", key_env="COHERE_API_KEY",
                 website="https://docs.cohere.com/docs/rerank",
                 note="`rerank-v5.0-pro` for the highest quality."),
    RerankerSpec("jina", "Jina AI", "jina-reranker-v3.5",
                 url="https://api.jina.ai/v1/rerank", key_env="JINA_API_KEY",
                 website="https://jina.ai/reranker/"),
    RerankerSpec("voyage", "Voyage AI", "rerank-3",
                 url="https://api.voyageai.com/v1/rerank", key_env="VOYAGE_API_KEY",
                 website="https://docs.voyageai.com/docs/reranker",
                 note="`rerank-3-lite` for lower latency."),
    RerankerSpec("local", "Local cross-encoder", "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 extra="rerank-local",
                 website="https://sbert.net/docs/cross_encoder/pretrained_models.html",
                 note="Runs on your machine; no key. `BAAI/bge-reranker-v2-m3` for "
                 "non-English text."),
    RerankerSpec("litellm", "LiteLLM", "", extra="litellm",
                 website="https://docs.litellm.ai/docs/rerank",
                 note="Bedrock, Azure AI, Together and more. Name the model as LiteLLM "
                 "does."),
    RerankerSpec("fake", "Fake (tests)", "word-overlap",
                 note="Offline word-overlap scoring for tests."),
)

RERANKER_BY_NAME: dict[str, RerankerSpec] = {spec.name: spec for spec in RERANKERS}
#: "none" turns reranking off, and is the default.
RERANKER_PROVIDERS: tuple[str, ...] = ("none", *RERANKER_BY_NAME)
