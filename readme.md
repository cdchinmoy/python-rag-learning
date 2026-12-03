# Python RAG Learning Journey

A hands-on Python project focused on learning and building Retrieval-Augmented Generation (RAG) systems step by step, from basic concepts to production-ready RAG and Agentic RAG.

The project combines theoretical concepts with practical implementation using open-source tools and LLM APIs.

## 🎯 Project Objectives

- Understand how Retrieval-Augmented Generation works.
- Learn document ingestion and text preprocessing.
- Implement text chunking strategies.
- Generate embeddings using Sentence Transformers.
- Understand vector databases and similarity search.
- Integrate Large Language Models (LLMs).
- Build context-aware AI applications.
- Implement source citations and conversation history.
- Explore advanced RAG techniques.
- Learn how to build Agentic RAG applications.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector similarity search |
| Groq | LLM inference |
| NumPy | Numerical operations |
| python-dotenv | Environment configuration |
| FastAPI | API development (planned) |
| Qdrant | Vector database (planned) |

## 📁 Project Structure

```text
python-rag-learning/
│
├── data/
│   └── documents.json
│
├── vector_store/
│   ├── faiss.index
│   └── chunks.json
│
├── services/
│   ├── chunking_service.py
│   ├── embedding_service.py
│   ├── vector_store_service.py
│   ├── retrieval_service.py
│   ├── llm_service.py
│   └── rag_service.py
│
├── test_embeddings.py
├── test_vector_store.py
├── test_retrieval.py
├── test_rag.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/python-rag-learning.git

cd python-rag-learning
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model
```

Never commit your actual `.env` file or API key.

### 5. Run the RAG application

```bash
python test_rag.py
```

## 🧠 Learning Roadmap

The project is being developed incrementally.

| Step | Topic | Status |
|---|---|---|
| 01 | Structured document ingestion | ✅ Completed |
| 02 | Text chunking | ✅ Completed |
| 03 | Embedding generation | ✅ Completed |
| 04 | FAISS vector store | ✅ Completed |
| 05 | Semantic retrieval | ✅ Completed |
| 06 | Similarity threshold and metadata filtering | ✅ Completed |
| 07 | LLM integration with Groq | ✅ Completed |
| 08 | Reusable RAG service and source citations | 🚧 In progress |
| 09 | Conversation history | 📌 Planned |
| 10 | PDF, DOCX and TXT ingestion | 📌 Planned |
| 11 | Advanced chunking strategies | 📌 Planned |
| 12 | Hybrid search (BM25 + vector search) | 📌 Planned |
| 13 | Reranking | 📌 Planned |
| 14 | RAG evaluation | 📌 Planned |
| 15 | FastAPI integration | 📌 Planned |
| 16 | Qdrant vector database | 📌 Planned |
| 17 | Agentic RAG | 📌 Planned |

## 🔍 Current RAG Architecture

```text
              User Question
                    |
                    v
             Query Embedding
                    |
                    v
             FAISS Vector Search
                    |
                    v
             Relevant Chunks
                    |
                    v
              Context Builder
                    |
                    v
               Groq LLM
                    |
                    v
             Generated Answer
                    |
                    v
             Source Documents
```

## 📚 Key Concepts

### Retrieval-Augmented Generation

RAG combines information retrieval with language generation. Instead of relying only on the knowledge learned during model training, the application retrieves relevant information from an external knowledge base and provides it as context to the LLM.

### Embeddings

Embeddings convert text into numerical vectors that represent semantic meaning.

This project currently uses `all-MiniLM-L6-v2`, which generates 384-dimensional embeddings.

### Vector Search

FAISS is used to store and search embeddings efficiently.

The current implementation uses `IndexFlatIP` with normalized embeddings for cosine-similarity-based retrieval.

### LLM Integration

Groq is used to generate answers using the retrieved document context.

## 🔮 Future Enhancements

- Sentence-aware and semantic chunking.
- Hybrid retrieval using BM25 and vector search.
- Cross-encoder reranking.
- Metadata-aware retrieval.
- Source-grounded answer citations.
- Conversation memory.
- Document upload and ingestion APIs.
- Qdrant integration.
- RAG performance evaluation.
- Agentic workflows with tool calling.

## 🤝 Learning Approach

This is an educational, hands-on project.

Each stage focuses on:

1. Understanding the underlying theory.
2. Implementing the feature in Python.
3. Testing with practical examples.
4. Understanding the output.
5. Improving the implementation incrementally.

## 📌 Project Status

**Currently:** Building a reusable RAG pipeline with source tracking.

More features will be added as the learning journey progresses.

## 📄 License

This project is licensed under the MIT License.