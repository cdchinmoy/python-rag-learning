
from typing import List, Dict
import uuid


class ChunkingService:

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> List[str]:

        if not text or not text.strip():
            return []

        chunks = []
        start = 0

        while start < len(text):

            end = start + self.chunk_size

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            start += self.chunk_size - self.chunk_overlap

        return chunks

    def create_chunks(
        self,
        documents: List[Dict]
    ) -> List[Dict]:

        all_chunks = []

        for document in documents:

            text_chunks = self.split_text(
                document["content"]
            )

            for chunk_number, chunk_text in enumerate(
                text_chunks, start=1
            ):

                chunk = {
                    "chunk_id": str(uuid.uuid4()),
                    "document_id": document["id"],
                    "title": document["title"],
                    "category": document["category"],
                    "source": document["source"],
                    "chunk_number": chunk_number,
                    "content": chunk_text
                }

                all_chunks.append(chunk)
        print(all_chunks)
        return all_chunks
