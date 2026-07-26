import os
import re
import glob


class DocumentProcessor:
    """
    Handles NLP document loading, text cleaning, and sliding-window chunking
    for the DSA RAG chatbot.
    """

    def __init__(self, data_directory: str = "data"):
        self.data_directory = data_directory

    @staticmethod
    def preprocess_text(text: str) -> str:
        """
        Applies standard NLP preprocessing steps:
        1. Convert text to lowercase for uniformity.
        2. Remove non-printable or unwanted special characters while preserving readable punctuation & technical symbols.
        3. Normalize whitespace (collapsing multiple spaces, tabs, and newlines).

        NOTE ON STEMMING / LEMMATIZATION:
        Stemming and lemmatization are intentionally omitted to preserve exact technical terms
        (e.g., 'indexing', 'traversal', 'arrays') and because sentence-transformer encoders native tokenizers
        capture syntax inflections accurately without word-root truncation.
        """
        # Step 1: Lowercase conversion
        text = text.lower()

        # Step 2: Remove unwanted control characters or obscure symbols while retaining technical punctuation
        text = re.sub(r'[^\w\s\.\,\?\!\-\(\)\[\]\{\}\:\;\/\+\=\*\#\<\>]', ' ', text)

        # Step 3: Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
        """
        Splits text into chunks of `chunk_size` words with `overlap` words overlap.
        The 80-word overlap acts as a sliding context buffer to ensure boundary explanations,
        code snippets, and algorithms remain intact across adjacent chunks.
        """
        words = text.split()
        if not words:
            return []

        chunks = []
        step = chunk_size - overlap  # Step size: 400 - 80 = 320 words
        if step <= 0:
            step = chunk_size

        for i in range(0, len(words), step):
            chunk_words = words[i:i + chunk_size]
            chunk = " ".join(chunk_words)
            chunks.append(chunk)
            if i + chunk_size >= len(words):
                break

        return chunks

    def load_and_process_documents(self, chunk_size: int = 400, overlap: int = 80) -> list[dict]:
        """
        Reads all `.txt` files in `self.data_directory`, applies NLP preprocessing,
        and chunks them using a sliding window.

        Returns a list of dicts: `[{"text": chunk, "source": file_name}, ...]`
        """
        if not os.path.exists(self.data_directory):
            raise FileNotFoundError(f"Data directory '{self.data_directory}' does not exist.")

        file_paths = glob.glob(os.path.join(self.data_directory, "*.txt"))
        if not file_paths:
            raise FileNotFoundError(f"No .txt files found in directory '{self.data_directory}'.")

        processed_chunks = []

        for file_path in sorted(file_paths):
            file_name = os.path.basename(file_path)
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()

            cleaned_text = self.preprocess_text(raw_text)
            chunks = self.chunk_text(cleaned_text, chunk_size=chunk_size, overlap=overlap)

            for chunk in chunks:
                processed_chunks.append({
                    "text": chunk,
                    "source": file_name
                })

        return processed_chunks
