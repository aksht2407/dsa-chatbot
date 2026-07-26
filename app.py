import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv

import rag

# Load environment variables from .env file if available
load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI.
    On application startup, initializes or loads the FAISS vector index.
    """
    try:
        rag.initialize_rag()
        print("✓ FAISS index initialized successfully.")
    except Exception as e:
        print(f"⚠️ Warning: Could not initialize FAISS index on startup: {str(e)}")
    yield


# Initialize FastAPI application
app = FastAPI(
    title="DSA RAG Chatbot",
    description="An interview-friendly RAG Chatbot for Data Structures and Algorithms",
    version="1.0.0",
    lifespan=lifespan
)

# Mount static files directory if present
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")


class QuestionRequest(BaseModel):
    """Request model for /ask endpoint."""
    question: str = Field(..., example="Explain Merge Sort", description="The DSA question to ask the chatbot")


class AnswerResponse(BaseModel):
    """Response model for /ask endpoint."""
    answer: str


class ReindexResponse(BaseModel):
    """Response model for /reindex endpoint."""
    status: str
    message: str
    chunks_indexed: int


@app.get("/", include_in_schema=False)
def serve_ui():
    """Serves the interactive Web UI."""
    index_path = os.path.join("static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "DSA RAG Chatbot API is running. Access /docs for OpenAPI documentation."}


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """Returns application health status, FAISS index status, and OpenAI configuration."""
    api_key_configured = bool(os.getenv("OPENAI_API_KEY"))
    is_index_loaded = rag._vector_store.is_loaded()
    chunks_count = rag._vector_store.get_chunks_count() if is_index_loaded else 0

    return {
        "status": "healthy",
        "faiss_index_loaded": is_index_loaded,
        "chunks_indexed": chunks_count,
        "openai_api_key_set": api_key_configured
    }


@app.post("/ask", response_model=AnswerResponse, status_code=status.HTTP_200_OK)
def ask_question(request: QuestionRequest):
    """
    POST /ask
    Accepts a question in JSON format and retrieves top relevant chunks
    from FAISS vector database to generate answer using OpenAI GPT strictly based on context.
    """
    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty."
        )

    try:
        answer = rag.answer_dsa_question(request.question.strip())
        return AnswerResponse(answer=answer)

    except FileNotFoundError as fnf_err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Knowledge base data missing: {str(fnf_err)}"
        )
    except RuntimeError as rt_err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Vector Index Error: {str(rt_err)}"
        )
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(val_err)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing your request: {str(e)}"
        )


@app.post("/reindex", response_model=ReindexResponse, status_code=status.HTTP_200_OK)
def reindex_knowledge_base():
    """
    POST /reindex
    Rebuilds vector embeddings and FAISS index after updating or adding new text files in data/.
    """
    try:
        num_chunks = rag.build_and_save_index()
        return ReindexResponse(
            status="success",
            message="Knowledge base reindexed successfully.",
            chunks_indexed=num_chunks
        )
    except FileNotFoundError as fnf_err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Cannot reindex: {str(fnf_err)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Reindexing failed: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
