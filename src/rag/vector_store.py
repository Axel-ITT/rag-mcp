from qdrant_client import QdrantClient, models

from src.rag.config import (
    QDRANT_URL,
    QDRANT_COLLECTION,
    EMBEDDING_DIMENSIONS,
)

client = QdrantClient(url=QDRANT_URL)


def initialize_collection():
    """
    Create the Qdrant collection if it doesn't exist.
    """

    if not client.collection_exists(QDRANT_COLLECTION):

        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=models.VectorParams(
                size=EMBEDDING_DIMENSIONS,
                distance=models.Distance.COSINE
            )
        )


def delete_document(source: str):
    """
    Remove existing chunks for a document before re-indexing.
    """

    client.delete(
        collection_name=QDRANT_COLLECTION,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source)
                    )
                ]
            )
        ),
        wait=True
    )


def store_chunks(chunks: list[dict]):
    """
    Store document chunks and their embeddings.
    """

    if not chunks:
        return

    points = [
        models.PointStruct(
            id=chunk["id"],
            vector=chunk["embedding"],
            payload={
                "text": chunk["text"],
                "source": chunk["source"],
                "page": chunk["page"],
                "chunk_index": chunk["chunk_index"]
            }
        )
        for chunk in chunks
    ]

    client.upsert(
        collection_name=QDRANT_COLLECTION,
        points=points,
        wait=True
    )

"""
Example chunk
chunk = {
    "id": "chunk-001",
    "text": "Python ist eine Programmiersprache.",
    "embedding": [0.12, -0.34, 0.56, 0.78],
    "source": "python_guide.pdf",
    "page": 5,
    "chunk_index": 0
}
"""
