
from services.embedding_service import EmbeddingService
from services.vector_store_service import VectorStoreService
from services.retrieval_service import RetrievalService


def main():

    # Load embedding model
    embedding_service = EmbeddingService()

    # Load existing FAISS index and chunks
    vector_store = VectorStoreService()
    vector_store.load()

    # Initialize retrieval service
    retrieval_service = RetrievalService(
        vector_store=vector_store,
        embedding_service=embedding_service
    )

    # Ask question
    query = "Which payment methods do you accept?"

    results = retrieval_service.search(
        query=query,
        top_k=3,
        score_threshold=0.65
    )

    print("\nUser question:", query)

    print("\nRetrieved results")
    print("=================")

    for result in results:

        print("\n-------------------------")
        print("Similarity score:", result["score"])
        print("Document ID:", result["document_id"])
        print("Title:", result["title"])
        print("Content:", result["content"])


if __name__ == "__main__":
    main()
