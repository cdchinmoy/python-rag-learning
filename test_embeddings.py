
import json

from services.chunking_service import ChunkingService
from services.embedding_service import EmbeddingService


def main():

    # Load documents
    with open("data/documents.json", "r", encoding="utf-8") as file:
        documents = json.load(file)

    # Generate chunks
    chunking_service = ChunkingService(
        chunk_size=100,
        chunk_overlap=20
    )

    chunks = chunking_service.create_chunks(documents)

    print("Total chunks:", len(chunks))

    # Generate embeddings
    embedding_service = EmbeddingService()

    texts = [chunk["content"] for chunk in chunks]

    embeddings = embedding_service.generate_embeddings(texts)

    print("\nEmbedding information")
    print("---------------------")

    print("Number of embeddings:", len(embeddings))
    print("Embedding dimensions:", embeddings.shape)
    print("First embedding:", embeddings[0])
    print("First embedding length:", len(embeddings[0]))


if __name__ == "__main__":
    main()
