# Document Q&A System - FastAPI

A RESTful API for document-based question answering using Retrieval-Augmented Generation (RAG) with Ollama models.

## Features

- 📄 **Document Upload**: Support for TXT, PDF, DOCX, and Markdown files
- 🤖 **AI-Powered Q&A**: Ask questions and get answers based on document context
- 🔍 **Semantic Search**: Uses embeddings for intelligent document retrieval
- 💾 **Session Management**: Multiple concurrent document sessions
- ⚡ **Fast & Scalable**: Built with FastAPI for high performance

## Architecture

- **FastAPI**: Web framework for building APIs
- **LangChain**: Framework for RAG implementation
- **Ollama**: Local LLM and embedding models
- **FAISS**: Vector database for semantic search

## Prerequisites

1. **Python 3.8+**
2. **Ollama** (for running local LLMs)

## Installation

### 1. Install Ollama

```bash
# On Linux/macOS
curl -fsSL https://ollama.com/install.sh | sh

# Start Ollama service
ollama serve
```

### 2. Pull Required Models

```bash
# Pull embedding model
ollama pull all-minilm

# Pull LLM model for answering questions
ollama pull gemma3
```

### 3. Install Python Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Start the Server

```bash
python main.py
```

The API will be available at `http://localhost:8000`

### API Documentation

Interactive API docs available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## API Endpoints

### 1. Upload Document

**POST** `/upload`

Upload a document to create a new Q&A session.

**Parameters:**
- `file`: Document file (multipart/form-data)
- `chunk_size` (optional): Size of text chunks (default: 400)
- `chunk_overlap` (optional): Overlap between chunks (default: 50)

**Response:**
```json
{
  "session_id": "uuid-string",
  "document_name": "example.txt",
  "created_at": "2025-01-01T12:00:00",
  "chunk_count": 49
}
```

**Example using cURL:**
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@document.txt" \
  -F "chunk_size=400" \
  -F "chunk_overlap=50"
```

**Example using Python:**
```python
import requests

url = "http://localhost:8000/upload"
files = {"file": open("document.txt", "rb")}
response = requests.post(url, files=files)
session_data = response.json()
session_id = session_data["session_id"]
print(f"Session ID: {session_id}")
```

### 2. Ask Question

**POST** `/ask`

Ask a question about an uploaded document.

**Request Body:**
```json
{
  "session_id": "uuid-string",
  "question": "What is machine learning?",
  "k": 5
}
```

**Response:**
```json
{
  "answer": "Machine learning is...",
  "sources": [
    {
      "content": "relevant text chunk",
      "metadata": {}
    }
  ],
  "session_id": "uuid-string"
}
```

**Example using cURL:**
```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "your-session-id",
    "question": "What is machine learning?",
    "k": 5
  }'
```

**Example using Python:**
```python
import requests

url = "http://localhost:8000/ask"
payload = {
    "session_id": session_id,
    "question": "What is machine learning?",
    "k": 5
}
response = requests.post(url, json=payload)
result = response.json()
print(f"Answer: {result['answer']}")
print(f"Sources: {len(result['sources'])} chunks used")
```

### 3. Get Session Info

**GET** `/sessions/{session_id}`

Retrieve information about a session.

**Example:**
```bash
curl "http://localhost:8000/sessions/your-session-id"
```

### 4. List All Sessions

**GET** `/sessions`

List all active sessions.

**Example:**
```bash
curl "http://localhost:8000/sessions"
```

### 5. Delete Session

**DELETE** `/sessions/{session_id}`

Delete a session and clean up associated files.

**Example:**
```bash
curl -X DELETE "http://localhost:8000/sessions/your-session-id"
```

## Complete Example Workflow

```python
import requests

# Base URL
BASE_URL = "http://localhost:8000"

# 1. Upload document
with open("machine_learning_guide.txt", "rb") as f:
    files = {"file": f}
    response = requests.post(f"{BASE_URL}/upload", files=files)
    session = response.json()
    session_id = session["session_id"]
    print(f"✅ Document uploaded - Session: {session_id}")
    print(f"📊 Chunks created: {session['chunk_count']}")

# 2. Ask questions
questions = [
    "What is machine learning?",
    "What are the types of machine learning?",
    "How does supervised learning work?"
]

for question in questions:
    payload = {
        "session_id": session_id,
        "question": question,
        "k": 5
    }
    response = requests.post(f"{BASE_URL}/ask", json=payload)
    result = response.json()
    
    print(f"\n❓ Question: {question}")
    print(f"💡 Answer: {result['answer']}")
    print(f"📚 Sources used: {len(result['sources'])}")

# 3. Clean up (optional)
# requests.delete(f"{BASE_URL}/sessions/{session_id}")
```

## Configuration

### Changing Models

Edit `qa_engine.py` to use different Ollama models:

```python
class QAEngine:
    def __init__(
        self,
        embedding_model: str = "all-minilm",  # Change embedding model
        llm_model: str = "gemma3",            # Change LLM model
        temperature: float = 0.5              # Adjust creativity
    ):
        ...
```

Available Ollama models:
- **Embeddings**: `all-minilm`, `nomic-embed-text`, `mxbai-embed-large`
- **LLMs**: `gemma3`, `llama3`, `mistral`, `phi3`

### Adjusting Chunk Settings

When uploading documents, adjust chunking parameters:

```python
# Larger chunks = more context, fewer chunks
response = requests.post(url, files=files, data={
    "chunk_size": 1000,
    "chunk_overlap": 100
})

# Smaller chunks = more precise retrieval, more chunks
response = requests.post(url, files=files, data={
    "chunk_size": 200,
    "chunk_overlap": 20
})
```

## Project Structure

```
.
├── main.py                 # FastAPI application
├── document_processor.py   # Document loading and chunking
├── qa_engine.py           # RAG implementation
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── uploads/              # Temporary document storage
└── vectorstores/         # FAISS vector databases
```

## Error Handling

The API returns appropriate HTTP status codes:

- `200`: Success
- `400`: Bad request (invalid file type, etc.)
- `404`: Session not found
- `500`: Internal server error

Example error response:
```json
{
  "detail": "Session not found. Please upload a document first."
}
```

## Performance Tips

1. **Chunk Size**: Adjust based on your documents
   - Technical docs: 200-400 tokens
   - Books/articles: 500-1000 tokens

2. **Number of Retrieved Chunks (k)**:
   - More chunks = better context but slower
   - Start with k=5, adjust based on results

3. **Model Selection**:
   - Smaller models (gemma3) = faster responses
   - Larger models (llama3) = better quality

## Limitations

- **File Types**: Currently supports TXT, PDF, DOCX, MD
- **Session Storage**: In-memory (use Redis for production)
- **Scalability**: Single-server setup (use load balancer for scale)
- **Security**: No authentication (add JWT/API keys for production)

## Production Deployment

For production use, consider:

1. **Add authentication** (JWT, API keys)
2. **Use Redis** for session management
3. **Add rate limiting** (slowapi)
4. **Set up monitoring** (Prometheus, Grafana)
5. **Use PostgreSQL** for persistent storage
6. **Deploy with Docker** and orchestrate with Kubernetes
7. **Add HTTPS** with SSL certificates

## Troubleshooting

### Ollama Connection Issues

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Restart Ollama
killall ollama
ollama serve
```

### Model Not Found

```bash
# List available models
ollama list

# Pull missing model
ollama pull model-name
```

### Memory Issues

Reduce chunk size or use smaller models:
```python
# In main.py upload endpoint
chunk_size: int = 200  # Smaller chunks
```
