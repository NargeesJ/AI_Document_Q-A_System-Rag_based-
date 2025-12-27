"""
FastAPI Document Q&A System
Upload documents and ask questions based on their context using RAG
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
import shutil
from pathlib import Path
import uuid
from datetime import datetime

from document_processor import DocumentProcessor
from qa_engine import QAEngine

app = FastAPI(
    title="Document Q&A API",
    description="Upload documents and ask questions based on their content",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Storage directories
UPLOAD_DIR = Path("uploads")
VECTORSTORE_DIR = Path("vectorstores")
UPLOAD_DIR.mkdir(exist_ok=True)
VECTORSTORE_DIR.mkdir(exist_ok=True)

# In-memory session storage (in production, use Redis or a database)
sessions = {}


class QuestionRequest(BaseModel):
    """Request model for asking questions"""
    session_id: str
    question: str
    k: int = 5  # Number of relevant chunks to retrieve


class QuestionResponse(BaseModel):
    """Response model for question answers"""
    answer: str
    sources: List[dict]
    session_id: str


class SessionInfo(BaseModel):
    """Session information model"""
    session_id: str
    document_name: str
    created_at: str
    chunk_count: int


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Document Q&A API",
        "version": "1.0.0",
        "endpoints": {
            "POST /upload": "Upload a document",
            "POST /ask": "Ask a question about uploaded documents",
            "GET /sessions/{session_id}": "Get session information",
            "DELETE /sessions/{session_id}": "Delete a session"
        }
    }


@app.post("/upload", response_model=SessionInfo)
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = 400,
    chunk_overlap: int = 50
):
    """
    Upload a document and create a new Q&A session
    
    Parameters:
    - file: Document file (txt, pdf, docx)
    - chunk_size: Size of text chunks for processing
    - chunk_overlap: Overlap between chunks
    
    Returns:
    - session_id: Unique session identifier
    - document_name: Name of uploaded document
    - created_at: Timestamp of creation
    - chunk_count: Number of chunks created
    """
    try:
        # Generate unique session ID
        session_id = str(uuid.uuid4())
        
        # Validate file type
        allowed_extensions = ['.txt', '.pdf', '.docx', '.md']
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
            )
        
        # Save uploaded file
        file_path = UPLOAD_DIR / f"{session_id}_{file.filename}"
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process document
        processor = DocumentProcessor()
        chunks = processor.process_document(
            str(file_path),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        # Create vector store
        vectorstore_path = VECTORSTORE_DIR / session_id
        qa_engine = QAEngine()
        qa_engine.create_vectorstore(chunks, str(vectorstore_path))
        
        # Store session info
        session_info = {
            "session_id": session_id,
            "document_name": file.filename,
            "created_at": datetime.now().isoformat(),
            "chunk_count": len(chunks),
            "file_path": str(file_path),
            "vectorstore_path": str(vectorstore_path)
        }
        sessions[session_id] = session_info
        
        return SessionInfo(**session_info)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")


@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """
    Ask a question about an uploaded document
    
    Parameters:
    - session_id: Session identifier from upload
    - question: Question to ask
    - k: Number of relevant chunks to retrieve (default: 5)
    
    Returns:
    - answer: Answer to the question
    - sources: Source chunks used to answer
    - session_id: Session identifier
    """
    try:
        # Check if session exists
        if request.session_id not in sessions:
            raise HTTPException(
                status_code=404,
                detail="Session not found. Please upload a document first."
            )
        
        session_info = sessions[request.session_id]
        vectorstore_path = session_info["vectorstore_path"]
        
        # Load vector store and get answer
        qa_engine = QAEngine()
        qa_engine.load_vectorstore(vectorstore_path)
        
        result = qa_engine.answer_question(
            request.question,
            k=request.k
        )
        
        return QuestionResponse(
            answer=result["answer"],
            sources=result["sources"],
            session_id=request.session_id
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error answering question: {str(e)}")


@app.get("/sessions/{session_id}", response_model=SessionInfo)
async def get_session(session_id: str):
    """
    Get information about a session
    
    Parameters:
    - session_id: Session identifier
    
    Returns:
    - Session information
    """
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return SessionInfo(**sessions[session_id])


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str, background_tasks: BackgroundTasks):
    """
    Delete a session and its associated files
    
    Parameters:
    - session_id: Session identifier
    
    Returns:
    - Success message
    """
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    session_info = sessions[session_id]
    
    # Schedule cleanup in background
    def cleanup():
        try:
            # Remove uploaded file
            if os.path.exists(session_info["file_path"]):
                os.remove(session_info["file_path"])
            
            # Remove vectorstore directory
            vectorstore_path = Path(session_info["vectorstore_path"])
            if vectorstore_path.exists():
                shutil.rmtree(vectorstore_path)
        except Exception as e:
            print(f"Error cleaning up session {session_id}: {e}")
    
    background_tasks.add_task(cleanup)
    del sessions[session_id]
    
    return {"message": f"Session {session_id} deleted successfully"}


@app.get("/sessions")
async def list_sessions():
    """
    List all active sessions
    
    Returns:
    - List of session information
    """
    return {
        "sessions": [
            SessionInfo(**info) for info in sessions.values()
        ],
        "count": len(sessions)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)