import ollama

from src.rag.config import (
    OLLAMA_BASE_URL,
    OLLAMA_EMBED_MODEL,
)

client = ollama.Client(host=OLLAMA_BASE_URL)


def embed_documents(texts: list[str]) -> list[list[float]]:
    """
    Generate document embeddings using Nomic.
    """

    if not texts:
        return []

    prefixed_texts = [
        f"search_document: {text}"
        for text in texts
    ]

    response = client.embed(
        model=OLLAMA_EMBED_MODEL,
        input=prefixed_texts
    )

    return response.embeddings


def embed_query(text: str) -> list[float]:
    """
    Generate an embedding for a search query.
    """

    response = client.embed(
        model=OLLAMA_EMBED_MODEL,
        input=f"search_query: {text}"
    )

    return response.embeddings[0]