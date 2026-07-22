from langchain_openai import OpenAIEmbeddings
from langgraph.store.base import BaseStore

from app.config.settings import settings
from app.core.lazy_loader import MissingKeyStrategy, lazy_provider, providers


@lazy_provider(
    name="tool_embeddings",
    required_keys=[settings.OPENAI_API_KEY],
    strategy=MissingKeyStrategy.WARN,
    auto_initialize=False,
    warning_message="Embeddings not configured. Tool discovery using tool_retrieval tool will fail. "
    "Sometimes agent calls tool_retrieval for tool discovery. This may lead to errors when agent is invoked.",
)
def init_embeddings() -> OpenAIEmbeddings:
    # text-embedding-3-small (1536-dim): high rate limits vs the Gemini free
    # tier, which 429s on GAIA's bulk tool indexing at startup.
    return OpenAIEmbeddings(model="text-embedding-3-small")


async def get_tools_store() -> BaseStore:
    tools_store = await providers.aget("chroma_tools_store")
    if tools_store is None:
        raise RuntimeError("Tools store not available")
    return tools_store
