
import numpy as np


class RetrievalService:

    def __init__(self, vector_store, embedding_service):

        self.vector_store = vector_store
        self.embedding_service = embedding_service

    def search(
        self,
        query: str,
        top_k: int = 3,
        score_threshold: float = 0.40,
        category: str = None
    ):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if self.vector_store.index is None:
            raise ValueError("Vector store is not loaded")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if not -1 <= score_threshold <= 1:
            raise ValueError("Invalid similarity threshold")

        query_embedding = self.embedding_service.generate_embeddings(
            [query]
        )

        # Search all vectors so category filtering is accurate
        scores, indices = self.vector_store.index.search(
            query_embedding,
            self.vector_store.index.ntotal
        )

        results = []

        for score, index_position in zip(scores[0], indices[0]):

            if index_position == -1:
                continue

            if float(score) < score_threshold:
                continue

            chunk = self.vector_store.chunks[index_position]

            # Optional metadata filtering
            if category and chunk["category"] != category:
                continue

            results.append({
                "score": float(score),
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "title": chunk["title"],
                "category": chunk["category"],
                "source": chunk["source"],
                "content": chunk["content"]
            })

            if len(results) >= top_k:
                break

        return results
