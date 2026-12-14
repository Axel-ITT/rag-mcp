import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

load_dotenv()

client = QdrantClient(
    url=os.getenv("QDRANT_URL")
)

collection = os.getenv("QDRANT_COLLECTION")

if not client.collection_exists(collection):
    client.create_collection(
        collection_name=collection,
        vectors_config=models.VectorParams(
            size=768,
            distance=models.Distance.COSINE
        )
    )

print(f"Collection '{collection}' ready!")