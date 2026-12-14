from qdrant_client import QdrantClient

from src.rag.config import (
    QDRANT_URL,
    QDRANT_COLLECTION,
)

client = QdrantClient(url=QDRANT_URL)

result = client.count(
    collection_name=QDRANT_COLLECTION,
    exact=True
)

print("Indexed vectors:", result.count)

assert result.count > 0, "No vectors found!"

print("Qdrant indexing test successful!")