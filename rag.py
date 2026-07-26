import os
from src.document_processor import DocumentProcessor
from src.vector_store import FAISSVectorStore
from src.llm_client import LLMClient

# Constants for directories and files
DATA_DIR = "data"
INDEX_DIR = "faiss_index"

# Global instances of modular components
_doc_processor = DocumentProcessor(data_directory=DATA_DIR)
_vector_store = FAISSVectorStore(index_dir=INDEX_DIR)
_llm_client = LLMClient()


def get_embedding_model():
    """Lazy loader for sentence-transformers embedding model."""
    return _vector_store.get_embedding_model()


def preprocess_text(text: str) -> str:
    """Applies standard NLP preprocessing steps without stemming/lemmatization."""
    return DocumentProcessor.preprocess_text(text)


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Splits text into sliding window chunks with overlap."""
    return DocumentProcessor.chunk_text(text, chunk_size=chunk_size, overlap=overlap)


def load_and_process_documents(data_directory: str = DATA_DIR) -> list[dict]:
    """Reads `.txt` files in `data_directory`, preprocesses, and chunks them."""
    processor = DocumentProcessor(data_directory=data_directory)
    return processor.load_and_process_documents()


def build_and_save_index() -> int:
    """Generates embeddings, L2 normalizes, builds FAISS index, and persists to disk."""
    chunks_data = _doc_processor.load_and_process_documents()
    return _vector_store.build_and_save_index(chunks_data)


def initialize_rag():
    """Loads existing FAISS index from disk or builds automatically if missing."""
    if not _vector_store.load_index():
        build_and_save_index()


def retrieve_top_k(query: str, top_k: int = 3) -> list[str]:
    """Preprocesses query and performs FAISS cosine similarity retrieval for Top-K chunks."""
    if not _vector_store.is_loaded():
        initialize_rag()
    cleaned_query = preprocess_text(query)
    return _vector_store.search(cleaned_query, top_k=top_k)


def build_prompt(context_chunks: list[str], question: str) -> str:
    """Builds strict prompt instructing LLM to answer ONLY using provided context."""
    return LLMClient.build_prompt(context_chunks, question)


def query_llm(prompt: str) -> str:
    """Sends formatted prompt to OpenAI GPT API with zero temperature."""
    return _llm_client.query_llm(prompt)


def answer_dsa_question(question: str) -> str:
    """End-to-end RAG pipeline for answering a DSA question."""
    context_chunks = retrieve_top_k(question, top_k=3)
    return _llm_client.generate_answer(context_chunks, question)
