
import os
import json
import faiss
import numpy as np


class VectorStoreService:

    def __init__(self, vector_dir="vector_store"):

        self.vector_dir = vector_dir
        os.makedirs(self.vector_dir, exist_ok=True)

        self.index_path = os.path.join(
            vector_dir, "faiss.index"
        )

        self.chunks_path = os.path.join(
            vector_dir, "chunks.json"
        )

        self.index = None
        self.chunks = []

    def create_index(self, embeddings, chunks):

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise ValueError("Embeddings must be a non-empty 2D array")

        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Number of chunks and embeddings must match")

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(embeddings)

        self.chunks = chunks

        self.save()

        print("FAISS index created successfully!")
        print("Total vectors:", self.index.ntotal)

    def save(self):

        if self.index is None:
            raise ValueError("No FAISS index to save")

        faiss.write_index(
            self.index,
            self.index_path
        )

        with open(
            self.chunks_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.chunks,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("Vector store saved successfully!")

    def load(self):

        if not os.path.exists(self.index_path):
            raise FileNotFoundError("FAISS index not found")

        if not os.path.exists(self.chunks_path):
            raise FileNotFoundError("Chunk metadata not found")

        self.index = faiss.read_index(self.index_path)

        with open(
            self.chunks_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.chunks = json.load(file)

        if self.index.ntotal != len(self.chunks):
            raise ValueError("FAISS index and chunk metadata are out of sync")

        print("Vector store loaded successfully!")
        print("Total vectors:", self.index.ntotal)
