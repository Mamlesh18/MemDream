"""One-line provider selection for the SDK.

Choosing models through settings means knowing which of six fields a provider
reads: OpenAI takes `openai_chat_model`, Azure takes a *deployment* name, Gemini
and Anthropic take their own. That is fine in a `.env` file written once, and
tedious in code.

So the SDK accepts a shorthand instead:

    MemDream(
        llm="openai:gpt-4o-mini",
        embeddings="openai:text-embedding-3-small",
        vector="faiss:./data/faiss",
        database="mongodb://localhost:27017/memdream",
        instructions="What to remember in your product ...",
    )

Each expands to the settings fields that provider actually reads. Anything not
expressible here — timeouts, retry counts, tuning thresholds — is still a plain
settings keyword, and the two mix freely.

**Credentials are deliberately not part of this.** `llm="openai:sk-...:gpt-4o"`
would put a key in source code, so keys stay in the environment
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `AZURE_OPENAI_API_KEY`, …).
"""

from __future__ import annotations

from typing import Any

from memdream.engine.core.exceptions import ConfigurationError
from memdream.engine.providers import registry as _registry

#: Spellings people reach for, mapped to the provider MemDream knows.
ALIASES: dict[str, str] = {
    "azure": "azure_openai",
    "azureopenai": "azure_openai",
    "claude": "anthropic",
    "google": "gemini",
    "googleai": "gemini",
    "grok": "xai",
    "hf": "huggingface",
    "together_ai": "together",
    "togetherai": "together",
    "mistralai": "mistral",
    "lm_studio": "lmstudio",
    "compatible": "openai_compatible",
    "custom": "openai_compatible",
}

#: Which field holds each provider's model, derived from the registry so a
#: provider added there is usable here with no further edits.
LLM_MODEL_FIELD: dict[str, str] = {
    name: _registry.CHAT_MODEL_FIELD[_registry.BY_NAME[name].adapter]
    for name in _registry.LLM_PROVIDERS
}
EMBEDDING_MODEL_FIELD: dict[str, str] = {
    name: _registry.EMBEDDING_MODEL_FIELD[_registry.BY_NAME[name].adapter]
    for name in _registry.EMBEDDING_PROVIDERS
}
EMBEDDING_DIMENSION_FIELD: dict[str, str] = {
    name: _registry.EMBEDDING_DIMENSION_FIELD[_registry.BY_NAME[name].adapter]
    for name in _registry.EMBEDDING_PROVIDERS
}

#: Where a vector store's one positional argument goes.
VECTOR_TARGET_FIELD: dict[str, str] = dict(_registry.VECTOR_TARGET_FIELD)

#: The keywords this module understands.
SHORTHAND_KEYS: tuple[str, ...] = (
    "llm", "embeddings", "vector", "database", "prompts", "rerank",
)

#: Rerankers by name, including "none".
RERANKERS: dict[str, str] = {name: name for name in _registry.RERANKER_PROVIDERS}


def _split(value: str, kind: str) -> tuple[str, str]:
    provider, _, rest = value.partition(":")
    provider = provider.strip().lower().replace("-", "_")
    provider = ALIASES.get(provider.replace("_", ""), ALIASES.get(provider, provider))
    if not provider:
        raise ConfigurationError(f"{kind} shorthand is empty. Expected 'provider:model'.")
    return provider, rest.strip()


def _known(provider: str, table: dict[str, str], kind: str) -> None:
    if provider not in table:
        raise ConfigurationError(
            f"Unknown {kind} provider {provider!r}. "
            f"Choose one of: {', '.join(sorted(table))}",
            details={"provider": provider},
        )


def expand(overrides: dict[str, Any]) -> dict[str, Any]:
    """Turn shorthand keywords into settings fields.

    Keywords this module does not own are passed through untouched, so
    `MemDream(llm="openai:gpt-4o-mini", log_level="DEBUG")` works.
    """
    resolved = {key: value for key, value in overrides.items() if key not in SHORTHAND_KEYS}

    llm = overrides.get("llm")
    if llm:
        provider, model = _split(str(llm), "llm")
        _known(provider, LLM_MODEL_FIELD, "LLM")
        resolved["llm_provider"] = provider
        field = LLM_MODEL_FIELD[provider]
        if model and field:
            resolved[field] = model

    embeddings = overrides.get("embeddings")
    if embeddings:
        provider, rest = _split(str(embeddings), "embeddings")
        chat_only = _registry.chat_only_message(provider)
        if chat_only:
            raise ConfigurationError(chat_only, details={"provider": provider})
        _known(provider, EMBEDDING_MODEL_FIELD, "embedding")
        resolved["embedding_provider"] = provider
        # The width is always the last part, so a model id that itself contains
        # colons (Bedrock's "amazon.titan-embed-text-v2:0") survives.
        model, _, dimensions = rest.rpartition(":") if ":" in rest else (rest, "", "")
        field = EMBEDDING_MODEL_FIELD[provider]
        if model and field:
            resolved[field] = model
        if dimensions:
            if not dimensions.isdigit():
                raise ConfigurationError(
                    f"Embedding width must be a number, got {dimensions!r}. "
                    "Expected 'provider:model' or 'provider:model:dimensions'."
                )
            field = EMBEDDING_DIMENSION_FIELD[provider]
            if field:
                resolved[field] = int(dimensions)

    vector = overrides.get("vector")
    if vector:
        provider, target = _split(str(vector), "vector")
        _known(provider, VECTOR_TARGET_FIELD, "vector store")
        resolved["vector_provider"] = provider
        field = VECTOR_TARGET_FIELD[provider]
        if target and field:
            # Chroma is a library or a server depending on what you point it at.
            if provider == "chroma" and target.startswith(("http://", "https://")):
                resolved["chroma_host"] = target
            else:
                resolved[field] = target

    database = overrides.get("database")
    # A connected database object is a different feature (`database=` on the
    # SDK); only a connection string is shorthand.
    if isinstance(database, str) and database:
        resolved.update(_database(database))

    prompts = overrides.get("prompts")
    if isinstance(prompts, str) and prompts:
        resolved["prompts_dir"] = prompts
    elif isinstance(prompts, dict) and prompts:
        resolved["prompts"] = prompts

    if "rerank" in overrides:
        resolved.update(_rerank(overrides["rerank"]))

    return resolved


def _database(dsn: str) -> dict[str, Any]:
    if dsn.startswith(("mongodb://", "mongodb+srv://")):
        fields: dict[str, Any] = {"database_provider": "mongodb", "mongodb_uri": dsn}
        # mongodb://host:27017/memdream — the path names the database, which is
        # how everyone writes a Mongo URI, even though the driver ignores it.
        tail = dsn.split("://", 1)[1]
        if "/" in tail:
            name = tail.split("/", 1)[1].split("?")[0].strip()
            if name:
                fields["mongodb_database"] = name
        return fields
    if dsn.startswith(("postgresql://", "postgres://")):
        return {"database_provider": "postgres", "postgres_dsn": dsn}
    raise ConfigurationError(
        f"Unrecognised database connection string {dsn.split('://')[0]!r}. "
        "Expected one starting mongodb://, mongodb+srv://, or postgresql://.",
    )


def _rerank(value: Any) -> dict[str, Any]:
    """`rerank="cohere"`, `rerank="cohere:rerank-v5.0-pro"`, `rerank="local"`;
    False or None turns it off."""
    if value is None or value is False or value == "":
        return {"reranker_provider": "none"}
    if value is True:
        raise ConfigurationError(
            'rerank=True does not say which reranker. Use rerank="cohere", "jina", '
            '"voyage", "local" or "litellm:<model>".'
        )
    provider, model = _split(str(value), "rerank")
    _known(provider, RERANKERS, "reranker")
    resolved: dict[str, Any] = {"reranker_provider": provider}
    if model:
        resolved["reranker_model"] = model
    return resolved
