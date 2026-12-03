
import os
import json
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer

DATA_PATH = "data/documents.json"
VECTOR_DIR = "vector_store"

os.makedirs(VECTOR_DIR, exist_ok=True)


def load_documents():

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        documents = json.load(file)

    if not documents:
        raise ValueError("No documents found!")

    return documents


def ingest_documents():

    # Step 1: Load structured documents
    documents = load_documents()

    print(f"Loaded {len(documents)} documents")

    # Step 2: Extract document content
    texts = [
        document["content"]
        for document in documents
    ]

    # Step 3: Load embedding model
    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    # Step 4: Generate embeddings
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = embeddings.astype("float32")

    # Step 5: Create FAISS index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    # Step 6: Save FAISS index
    faiss.write_index(
        index,
        os.path.join(VECTOR_DIR, "faiss.index")
    )

    # Step 7: Save document metadata in matching order
    with open(
        os.path.join(VECTOR_DIR, "documents.json"),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            documents,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Ingestion completed!")
    print("Total indexed documents:", index.ntotal)


if __name__ == "__main__":
    ingest_documents()
