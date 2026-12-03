
import json

from services.chunking_service import ChunkingService
from services.embedding_service import EmbeddingService
from services.vector_store_service import VectorStoreService


def main():

    with open(
        "data/documents.json",
        "r",
        encoding="utf-8"
    ) as file:
        documents = json.load(file)

    # Step 1: Chunking
    chunking_service = ChunkingService(
        chunk_size=100,
        chunk_overlap=20
    )

    chunks = chunking_service.create_chunks(documents)

    # Step 2: Embeddings
    embedding_service = EmbeddingService()

    texts = [chunk["content"] for chunk in chunks]

    embeddings = embedding_service.generate_embeddings(texts)

    # Step 3: Store in FAISS
    vector_store = VectorStoreService()

    vector_store.create_index(
        embeddings=embeddings,
        chunks=chunks
    )


if __name__ == "__main__":
    main()
