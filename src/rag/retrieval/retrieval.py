
from qdrant_client import QdrantClient

from rag.config import (
    QDRANT_URL,
    QDRANT_COLLECTION,
)

from rag.indexing.embeddings import embed_query


client = QdrantClient(url=QDRANT_URL)


def retrieve_documents(
    question: str,
    top_k: int = 5,
    score_threshold: float | None = None,
) -> list[dict]:
    """
    Retrieve the most relevant document chunks.
    """

    # 1. Generate query embedding
    query_vector = embed_query(question)

    # 2. Search Qdrant
    response = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        limit=top_k,
        score_threshold=score_threshold,
        with_payload=True,
    )

    # 3. Extract results
    results = []

    for point in response.points:
        payload = point.payload or {}

        results.append({
            "text": payload.get("text", ""),
            "source": payload.get("source", "Unknown"),
            "page": payload.get("page"),
            "chunk_index": payload.get("chunk_index"),
            "score": point.score,
        })

    return results
