from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from rag.indexing.ingestion import load_document
from rag.indexing.chunking import chunk_text
from rag.embeddings import embed_documents
from rag.indexing.vector_store import (
    initialize_collection,
    delete_document,
    store_chunks,
)
import logging

logger = logging.getLogger(__name__)

DOCUMENT_DIR = Path("data/documents")
BATCH_SIZE = 32


def index_document(file_path: Path):
    logger.info(f"Indexing: {file_path.name}")

    # 1. Extract document text
    pages = load_document(file_path)

    indexed_chunks = []

    # 2. Split each page into chunks
    for page in pages:

        chunks = chunk_text(page["text"])

        for index, chunk in enumerate(chunks):

            indexed_chunks.append({
                "text": chunk,
                "source": page["source"],
                "page": page["page"],
                "chunk_index": index
            })

    logger.info(f"Chunks created: {len(indexed_chunks)}")

    # 3. Generate embeddings in batches
    points = []

    for start in range(0, len(indexed_chunks), BATCH_SIZE):

        batch = indexed_chunks[start:start + BATCH_SIZE]

        texts = [item["text"] for item in batch]

        embeddings = embed_documents(texts)

        if len(embeddings) != len(batch):
            raise ValueError(
                f"Expected {len(batch)} embeddings, "
                f"received {len(embeddings)}"
            )

        for item, embedding in zip(batch, embeddings): #joins two lists on index

            # Stable IDs make indexing repeatable
            point_id = str(uuid5(
                NAMESPACE_URL,
                f"{item['source']}:{item['page']}:{item['chunk_index']}"
            ))

            points.append({
                **item,
                "id": point_id,
                "embedding": embedding
            })

    # 4. Replace previous chunks for this document
    delete_document(file_path.name)

    # 5. Store new vectors
    store_chunks(points)

    logger.info(f"Successfully indexed: {file_path.name}")


def main():

    initialize_collection()

    files = [
        path
        for path in DOCUMENT_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in [".pdf", ".txt", ".md"]
    ]

    if not files:
        logger.info("No documents found.")
        return

    logger.info(f"Found {len(files)} documents.")

    for file_path in files:
        index_document(file_path)

    logger.info("\nIndexing completed!")

if __name__ == "__main__":
    main()