"""
LLM-Powered Intelligent Query-Retrieval System
Main FastAPI application with authentication and API endpoints
"""

from fastapi import FastAPI, HTTPException, Depends, Header, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import os
import logging
import time
from contextlib import asynccontextmanager

from document_processor import DocumentProcessor
from embedding_engine import EmbeddingEngine
from retrieval_system import RetrievalSystem
from llm_responder import LLMResponder
from utils import setup_logging, validate_blob_url, download_document, cleanup_temp_files
from config import Settings

# Initialize settings and logging
settings = Settings()
setup_logging()
logger = logging.getLogger(__name__)

# Global components
document_processor = None
embedding_engine = None
retrieval_system = None
llm_responder = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup application components"""
    global document_processor, embedding_engine, retrieval_system, llm_responder
    
    # Startup
    logger.info("Initializing LLM Query-Retrieval System...")
    try:
        document_processor = DocumentProcessor()
        embedding_engine = EmbeddingEngine()
        retrieval_system = RetrievalSystem()
        llm_responder = LLMResponder()
        logger.info("System initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize system: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down system...")
    cleanup_temp_files()

# Initialize FastAPI app
app = FastAPI(
    title="LLM-Powered Intelligent Query-Retrieval System",
    description="Advanced document query system for insurance, legal, HR, and compliance domains",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response Models
class QueryRequest(BaseModel):
    """Request model for document query processing"""
    documents: str = Field(..., description="Blob URL to the document")
    questions: List[str] = Field(..., description="List of natural language questions")

class QueryResponse(BaseModel):
    """Response model with structured answers"""
    answers: List[str] = Field(..., description="List of detailed answers corresponding to questions")

class ErrorResponse(BaseModel):
    """Error response model"""
    error: str
    details: Optional[str] = None
    timestamp: str

# Authentication dependency
async def verify_token(authorization: str = Header(...)):
    """Verify Bearer token authentication"""
    expected_token = f"Bearer {settings.API_TOKEN}"
    if authorization != expected_token:
        logger.warning(f"Invalid token attempt: {authorization[:20]}...")
        raise HTTPException(
            status_code=401, 
            detail="Invalid authorization token"
        )
    return True

@app.post("/api/v1/hackrx/run", response_model=QueryResponse)
async def process_document_queries(
    request: QueryRequest,
    background_tasks: BackgroundTasks,
    _: bool = Depends(verify_token)
):
    """
    Main endpoint for processing document queries
    
    This endpoint:
    1. Downloads and validates the document
    2. Extracts and processes text content
    3. Creates embeddings and builds search index
    4. Processes each question using semantic retrieval
    5. Generates contextual answers using LLM
    6. Returns structured JSON responses
    """
    start_time = time.time()
    temp_files = []
    
    try:
        logger.info(f"Processing request with {len(request.questions)} questions")
        
        # Step 1: Validate and download document
        if not validate_blob_url(request.documents):
            raise HTTPException(
                status_code=400, 
                detail="Invalid document URL format"
            )
        
        document_path = await download_document(request.documents)
        temp_files.append(document_path)
        logger.info(f"Document downloaded: {document_path}")
        
        # Step 2: Process document and extract text
        document_content = await document_processor.process_document(document_path)
        logger.info(f"Document processed, extracted {len(document_content)} characters")
        
        # Step 3: Create embeddings and build search index
        chunks = embedding_engine.chunk_document(document_content)
        embeddings = await embedding_engine.create_embeddings(chunks)
        retrieval_system.build_index(embeddings, chunks)
        logger.info(f"Created {len(chunks)} chunks and built search index")
        
        # Step 4: Process each question
        answers = []
        for i, question in enumerate(request.questions):
            logger.info(f"Processing question {i+1}/{len(request.questions)}: {question[:50]}...")
            
            # Retrieve relevant context
            relevant_chunks = retrieval_system.retrieve_context(question, top_k=5)
            
            # Generate answer using LLM
            answer = await llm_responder.generate_answer(
                question=question,
                context_chunks=relevant_chunks,
                document_type="policy"  # Can be inferred from content
            )
            
            answers.append(answer)
            logger.info(f"Generated answer {i+1}: {len(answer)} characters")
        
        # Schedule cleanup
        background_tasks.add_task(cleanup_temp_files, temp_files)
        
        processing_time = time.time() - start_time
        logger.info(f"Request completed in {processing_time:.2f} seconds")
        
        return QueryResponse(answers=answers)
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Processing error: {str(e)}", exc_info=True)
        
        # Cleanup on error
        cleanup_temp_files(temp_files)
        
        raise HTTPException(
            status_code=500,
            detail=f"Internal processing error: {str(e)}"
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "LLM Query-Retrieval System",
        "version": "1.0.0",
        "timestamp": time.time()
    }

@app.get("/api/v1/status")
async def system_status():
    """Detailed system status"""
    return {
        "components": {
            "document_processor": document_processor is not None,
            "embedding_engine": embedding_engine is not None,
            "retrieval_system": retrieval_system is not None,
            "llm_responder": llm_responder is not None
        },
        "settings": {
            "max_chunk_size": settings.MAX_CHUNK_SIZE,
            "chunk_overlap": settings.CHUNK_OVERLAP,
            "embedding_model": settings.EMBEDDING_MODEL
        }
    }

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            timestamp=str(time.time())
        ).dict()
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            details=str(exc),
            timestamp=str(time.time())
        ).dict()
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
