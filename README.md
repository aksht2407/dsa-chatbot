# DSA RAG Chatbot 🤖📚

A production-quality, interview-friendly **Retrieval-Augmented Generation (RAG)** chatbot built specifically for **Data Structures and Algorithms (DSA)**.

This project avoids heavy framework abstractions like LangChain or LlamaIndex. Every step of the RAG pipeline—from NLP preprocessing and document chunking to vector embedding generation, FAISS indexing, top-k cosine similarity retrieval, context prompt construction, and LLM invocation—is implemented cleanly and explicitly in Python.

---

## 1. Project Overview

The objective of this chatbot is to answer **ONLY** Data Structures & Algorithms questions using a custom domain knowledge base located in `data/`.

Key behaviors:
- Answers technical questions about Arrays, Linked Lists, Trees, Graphs, Dynamic Programming, and Heaps.
- Refuses out-of-domain questions (e.g., movies, sports, politics).
- Responds politely with `"I couldn't find this information in my knowledge base."` if the requested answer is not present in the knowledge base.

---

## 2. Architecture

```
                                  [ Knowledge Base: data/*.txt ]
                                                │
                                                ▼
                                    [ NLP Preprocessing ]
                                                │
                                                ▼
                                  [ Sliding-Window Chunking ]
                                 (400 words / 80 words overlap)
                                                │
                                                ▼
                                  [ SentenceTransformer ]
                                   (all-MiniLM-L6-v2)
                                                │
                                                ▼
                                  [ FAISS Vector Index ] ◄──── Persisted on Disk
                                                │              (faiss_index/)
  [ User Question ]                             │
          │                                     │
          ▼                                     ▼
 [ Query Embedding ] ────► [ Cosine Similarity Top-3 Search ]
                                                │
                                                ▼
                                    [ Strict Prompt Assembly ]
                                                │
                                                ▼
                                       [ OpenAI GPT LLM ]
                                                │
                                                ▼
                                         [ JSON Response ]
```

---

## 3. RAG Pipeline

The RAG (Retrieval-Augmented Generation) pipeline consists of two distinct phases:

1. **Indexing Phase (Offline / Ingestion)**:
   - Load raw text files from `data/`.
   - Apply NLP preprocessing.
   - Split documents into overlapping chunks.
   - Generate dense vector representations using `all-MiniLM-L6-v2`.
   - Store vectors and metadata in a local FAISS index (`faiss_index/`).

2. **Query Phase (Online / Inactive)**:
   - User submits question via `POST /ask`.
   - Convert question into embedding.
   - Perform FAISS vector search to retrieve Top-3 context chunks.
   - Inject context into a strict prompt template.
   - Query OpenAI GPT API with zero temperature (`temperature=0.0`).
   - Return structured answer.

---

## 4. NLP Preprocessing

Applied in `rag.py` via `preprocess_text()`:
- **Lowercase Conversion**: Standardizes text representation (`text.lower()`).
- **Symbol Removal**: Removes unprintable characters while preserving technical punctuation (`[], {}, (), +, -, *, /`).
- **Whitespace Normalization**: Collapses repeated spaces, tabs, and newlines into single spaces.

### Why Stemming & Lemmatization Are Omitted:
- **Preserves Technical Accuracy**: In Computer Science, words like `arrays`, `indexing`, `sorted`, and `trees` carry exact domain meanings. Stemming converts `indexing` to `index` or `traversal` to `travers`, damaging technical clarity.
- **Transformer Encoder Native Capability**: The embedding model `all-MiniLM-L6-v2` relies on WordPiece tokenizers and attention mechanisms that inherently handle semantic and grammatical variations without needing rule-based root truncation.

---

## 5. Chunking Strategy

Implemented in `rag.py` via `chunk_text()`:
- **Chunk Size**: `400 words`
- **Overlap**: `80 words` (sliding step of 320 words)

### Why Chunk Overlap is Necessary:
Without overlap, dividing text at rigid word counts can split algorithms, time complexities, or explanations in half. Overlap creates a context bridge across adjacent chunks, ensuring boundary concepts are preserved intact in at least one chunk.

---

## 6. Embeddings

- **Model**: `all-MiniLM-L6-v2` via `sentence-transformers`
- **Vector Dimension**: `384`
- **Properties**: Lightweight, fast inference, trained on over 1 billion sentence pairs for semantic similarity.

---

## 7. FAISS Vector Database

- **Library**: `faiss-cpu`
- **Index Type**: `faiss.IndexFlatIP` (Inner Product index)
- **Normalization**: Vectors are $L_2$-normalized prior to insertion.
- **Persistence**:
  - `faiss_index/index.faiss`: Binary vector index file.
  - `faiss_index/chunks.pkl`: Pickled text and document metadata store.

---

## 8. Retrieval Mechanism

1. User query is preprocessed and converted into a 384-dimensional vector.
2. Query vector is $L_2$-normalized.
3. FAISS performs an Inner Product search (`IndexFlatIP`) to retrieve the top $K=3$ nearest neighbor vectors.
4. Corresponding text chunks are fetched from `chunks.pkl`.

---

## 9. Prompt Engineering

Prompt template constructed in `rag.py`:

```text
Context:
<retrieved context chunk 1>

---

<retrieved context chunk 2>

---

<retrieved context chunk 3>

Question:
<user question>

Instructions:

Answer ONLY using the context.

If answer cannot be found,
respond:

"I couldn't find this information in my knowledge base."
```

---

## 10. API Usage & Endpoints

### 1. `POST /ask`
Submit a question to the RAG chatbot.

**Request Body**:
```json
{
    "question": "Explain Merge Sort"
}
```

**Success Response (200 OK)**:
```json
{
    "answer": "Merge Sort is a divide-and-conquer sorting algorithm with O(n log n) time complexity..."
}
```

**Out-of-Domain Response (200 OK)**:
```json
{
    "answer": "I couldn't find this information in my knowledge base."
}
```

**Error Response (400 Bad Request)**:
```json
{
    "detail": "Question cannot be empty."
}
```

---

### 2. `POST /reindex`
Rebuild vector embeddings and FAISS index after updating files in `data/`.

**Response (200 OK)**:
```json
{
    "status": "success",
    "message": "Knowledge base reindexed successfully.",
    "chunks_indexed": 18
}
```

---

## 11. Folder Structure

```
rag-chatbot/
│
├── app.py          # FastAPI application & API endpoints
├── rag.py          # RAG pipeline logic (preprocessing, chunking, FAISS, OpenAI)
├── data/           # Knowledge base plain text files
│   ├── Arrays.txt
│   ├── LinkedList.txt
│   ├── Trees.txt
│   ├── Graphs.txt
│   ├── DP.txt
│   └── Heap.txt
├── faiss_index/    # Local FAISS index & metadata storage
├── requirements.txt# Project dependencies
├── .env.example    # Environment configuration template
└── README.md       # Documentation & interview guide
```

---

## 12. Technical Interview Questions & Answers

### Q1: What is Retrieval-Augmented Generation (RAG)?
**Answer**: RAG combines search retrieval with generative LLMs. Instead of relying solely on an LLM's parametric memory (which can hallucinate or be out of date), RAG retrieves relevant facts from a local vector database and injects them as grounding context into the LLM prompt.

### Q2: Why are vector embeddings needed?
**Answer**: Keyword search (like BM25) fails when user queries use different phrasing or synonyms (e.g. "fast pointer" vs "tortoise and hare"). Vector embeddings represent semantic meaning as high-dimensional numerical coordinates, allowing similarity algorithms to match related concepts regardless of exact wording.

### Q3: Why use a Vector Database (FAISS)?
**Answer**: Calculating cosine similarity across thousands of dense vectors linearly ($O(N)$) is slow. Vector databases like FAISS use optimized indexing structures (like Flat, IVF, or HNSW) and C++ matrix acceleration to perform nearest-neighbor vector search in milliseconds.

### Q4: Cosine Similarity vs. L2 Distance
**Answer**: Cosine similarity measures the angle between two vectors regardless of magnitude, ideal for text lengths. By $L_2$-normalizing all vectors ($\|v\| = 1$), the Inner Product $\langle u, v \rangle$ becomes mathematically identical to Cosine Similarity, enabling high-speed FAISS `IndexFlatIP` indexing.

### Q5: How does RAG reduce LLM Hallucination?
**Answer**: Hallucination occurs when an LLM generates plausible-sounding but false information due to missing training context. RAG restricts the LLM's answer scope by providing exact, verified context chunks and explicitly instructing the model to answer ONLY from the context or declare the answer unavailable.

---

## 13. Future Improvements

1. Hybrid Search: Combine sparse keyword search (BM25) with dense vector search (FAISS) for optimal retrieval.
2. Re-Ranking: Integrate a Cross-Encoder re-ranker to re-order top-k retrieved chunks before prompt generation.
3. Multi-Query Expansion: Use LLM to generate query variations to improve retrieval recall.
