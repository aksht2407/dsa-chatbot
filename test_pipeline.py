import sys
import os

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.abspath("."))

import rag
from src.document_processor import DocumentProcessor
from src.vector_store import FAISSVectorStore
from src.llm_client import LLMClient


def test_preprocessing():
    print("[1/6] Testing Text Preprocessor...")
    sample_text = "  Explain  MERGE   SORT!! (O(n log n)) with [arrays].  "
    cleaned = DocumentProcessor.preprocess_text(sample_text)
    assert "merge sort" in cleaned
    assert "[arrays]" in cleaned
    print("  ✓ Preprocessing text normalization passed.")


def test_chunking():
    print("[2/6] Testing Text Chunking...")
    sample_words = "word " * 1000
    chunks = DocumentProcessor.chunk_text(sample_words, chunk_size=400, overlap=80)
    assert len(chunks) > 1
    # First chunk word count
    assert len(chunks[0].split()) == 400
    print(f"  ✓ Text chunking created {len(chunks)} overlapping chunks as expected.")


def test_document_loading():
    print("[3/6] Testing Document Loader...")
    processor = DocumentProcessor(data_directory="data")
    chunks = processor.load_and_process_documents()
    assert len(chunks) > 0
    print(f"  ✓ Loaded and processed {len(chunks)} total chunks from data/ directory.")


def test_faiss_index_build_and_retrieval():
    print("[4/6] Testing FAISS Index Creation & Persistence...")
    chunks_count = rag.build_and_save_index()
    assert chunks_count > 0
    print(f"  ✓ FAISS Index successfully built with {chunks_count} chunks.")

    print("[5/6] Testing FAISS Top-K Vector Search...")
    queries = [
        "Explain Merge Sort",
        "What is a Binary Tree?",
        "Dynamic Programming concepts",
        "Heap data structure operations"
    ]

    for q in queries:
        top_chunks = rag.retrieve_top_k(q, top_k=3)
        assert len(top_chunks) == 3
        print(f"  ✓ Query: '{q}' -> Retrieved {len(top_chunks)} chunks.")


def test_prompt_assembly():
    print("[6/6] Testing LLM Prompt Construction...")
    chunks = ["Merge sort has time complexity O(n log n).", "It divides the array into halves."]
    prompt = LLMClient.build_prompt(chunks, "What is Merge Sort complexity?")
    assert "Instructions:" in prompt
    assert "I couldn't find this information in my knowledge base." in prompt
    print("  ✓ Strict LLM context prompt constructed correctly.")


if __name__ == "__main__":
    print("=" * 60)
    print("      RUNNING DSA RAG CHATBOT PIPELINE TESTS")
    print("=" * 60)
    try:
        test_preprocessing()
        test_chunking()
        test_document_loading()
        test_faiss_index_build_and_retrieval()
        test_prompt_assembly()
        print("=" * 60)
        print("🎉 ALL TESTS PASSED SUCCESSFULLY!")
        print("=" * 60)
    except Exception as e:
        print(f"❌ TEST FAILED: {str(e)}")
        sys.exit(1)
