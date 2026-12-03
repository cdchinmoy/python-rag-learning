
import json

from services.chunking_service import ChunkingService


def main():

    with open(
        "data/documents.json",
        "r",
        encoding="utf-8"
    ) as file:
        documents = json.load(file)

    chunking_service = ChunkingService(
        chunk_size=100,
        chunk_overlap=20
    )

    chunks = chunking_service.create_chunks(documents)

    print("Total documents:", len(documents))
    print("Total chunks:", len(chunks))

    for chunk in chunks:

        print("\n-------------------------")
        print("Chunk ID:", chunk["chunk_id"])
        print("Document ID:", chunk["document_id"])
        print("Chunk number:", chunk["chunk_number"])
        print("Content:", chunk["content"])


if __name__ == "__main__":
    main()
