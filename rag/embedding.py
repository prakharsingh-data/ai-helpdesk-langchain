import os
from typing import Sequence

from langchain_ollama import OllamaEmbeddings


def get_embeddings() -> OllamaEmbeddings:
    model_name = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    options = {"model": model_name}
    base_url = os.getenv("OLLAMA_BASE_URL")
    if base_url:
        options["base_url"] = base_url
    return OllamaEmbeddings(**options)


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    model = get_embeddings()
    return model.embed_documents(list(texts))


def embed_query(text: str) -> list[float]:
    model = get_embeddings()
    return model.embed_query(text)
