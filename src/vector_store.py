import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


class FAISSVectorStore:
    """
    Encapsulates FAISS vector database initialization, embedding generation,
    L2 normalization, persistence, and Top-K similarity retrieval.
    """

    def __init__(self, index_dir: str = "faiss_index", model_name: str = "all-MiniLM-L6-v2"):
        self.index_dir = index_dir
        self.model_name = model_name
        self.index_file = os.path.join(index_dir, "index.faiss")
        self.chunks_file = os.path.join(index_dir, "chunks.pkl")
        self._model = None
        self._index = None
        self._chunks = []

    def get_embedding_model(self) -> SentenceTransformer:
        """Lazy loads sentence transformer embedding model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def build_and_save_index(self, chunks_data: list[dict]) -> int:
        """
        Generates dense vector embeddings, normalizes vectors to unit L2 norm,
        adds them to a FAISS Inner Product index (IndexFlatIP), and persists to disk.
        """
        if not chunks_data:
            raise ValueError("No text content found to build index.")

        chunk_texts = [item["text"] for item in chunks_data]
        model = self.get_embedding_model()

        # Generate 384-dimensional embeddings
        embeddings = model.encode(chunk_texts, show_progress_bar=False, convert_to_numpy=True)
        embeddings = np.array(embeddings, dtype=np.float32)

        # L2-normalization transforms Inner Product into Cosine Similarity
        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        # Ensure index output directory exists
        os.makedirs(self.index_dir, exist_ok=True)

        # Persist index binary and metadata store
        faiss.write_index(index, self.index_file)
        with open(self.chunks_file, "wb") as f:
            pickle.dump(chunks_data, f)

        self._index = index
        self._chunks = chunks_data

        return len(chunks_data)

    def load_index(self) -> bool:
        """Loads FAISS index and chunk metadata from disk if available."""
        if os.path.exists(self.index_file) and os.path.exists(self.chunks_file):
            self._index = faiss.read_index(self.index_file)
            with open(self.chunks_file, "rb") as f:
                self._chunks = pickle.load(f)
            return True
        return False

    def is_loaded(self) -> bool:
        """Returns True if FAISS index and chunk metadata are loaded into memory."""
        return self._index is not None and len(self._chunks) > 0

    def search(self, query_text: str, top_k: int = 3) -> list[str]:
        """
        Encodes query text, normalizes vector, performs FAISS top-k inner product search,
        and returns matching text chunks.
        """
        if not self.is_loaded():
            raise RuntimeError("FAISS index is not loaded. Build or load index first.")

        model = self.get_embedding_model()
        query_embedding = model.encode([query_text], show_progress_bar=False, convert_to_numpy=True)
        query_embedding = np.array(query_embedding, dtype=np.float32)
        faiss.normalize_L2(query_embedding)

        distances, indices = self._index.search(query_embedding, top_k)

        results = []
        for idx in indices[0]:
            if 0 <= idx < len(self._chunks):
                results.append(self._chunks[idx]["text"])

        return results

    def get_chunks_count(self) -> int:
        """Returns the number of indexed chunks."""
        return len(self._chunks)
