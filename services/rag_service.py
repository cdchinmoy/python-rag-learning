
class RAGService:

    def __init__(self, retrieval_service, llm_service):
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service

    def ask(
        self,
        question: str,
        top_k: int = 3,
        score_threshold: float = 0.40,
        category: str = None
    ):

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        # 1. Retrieve relevant chunks
        results = self.retrieval_service.search(
            query=question,
            top_k=top_k,
            score_threshold=score_threshold,
            category=category
        )

        # 2. Handle no relevant results
        if not results:
            return {
                "question": question,
                "answer": (
                    "I could not find this information "
                    "in the available documents."
                ),
                "sources": []
            }

        # 3. Build context
        context = "\n\n".join(
            f"""
Source: {result['title']}
Document ID: {result['document_id']}
Content:
{result['content']}
"""
            for result in results
        )

        # 4. Generate answer using LLM
        answer = self.llm_service.generate_answer(
            question=question,
            context=context
        )

        # 5. Collect unique source documents
        sources_by_id = {}

        for result in results:
            document_id = result["document_id"]

            if document_id not in sources_by_id:
                sources_by_id[document_id] = {
                    "document_id": document_id,
                    "title": result["title"],
                    "source": result["source"],
                    "score": result["score"]
                }
            else:
                sources_by_id[document_id]["score"] = max(
                    sources_by_id[document_id]["score"],
                    result["score"]
                )

        # 6. Format sources
        sources = []

        for source in sources_by_id.values():
            sources.append({
                **source,
                "score": round(source["score"], 4)
            })

        # 7. Return structured response
        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }
