
from services.embedding_service import EmbeddingService
from services.vector_store_service import VectorStoreService
from services.retrieval_service import RetrievalService
from services.llm_service import LLMService
from services.rag_service import RAGService


def main():

    # Initialize embedding service
    embedding_service = EmbeddingService()

    # Load FAISS vector store
    vector_store = VectorStoreService()
    vector_store.load()

    # Initialize retrieval service
    retrieval_service = RetrievalService(
        vector_store,
        embedding_service
    )

    # Initialize LLM service
    llm_service = LLMService()

    # Initialize RAG service
    rag_service = RAGService(
        retrieval_service,
        llm_service
    )

    # Ask a question
    response = rag_service.ask(
        question="Which payment methods do you accept?",
        top_k=3,
        score_threshold=0.40
    )

    # Display response
    print("\n========== QUESTION ==========")
    print(response["question"])

    print("\n========== AI ANSWER ==========")
    print(response["answer"])

    print("\n========== SOURCES ==========")

    for source in response["sources"]:
        print(f"""
Title: {source['title']}
Document ID: {source['document_id']}
Source: {source['source']}
Similarity Score: {source['score']}
""")


if __name__ == "__main__":
    main()
