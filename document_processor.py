"""
Document Processor Module
Handles document loading and chunking
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from typing import List
from pathlib import Path


class DocumentProcessor:
    """Process and chunk documents for RAG"""
    
    def __init__(self):
        pass
    
    def process_document(
        self,
        file_path: str,
        chunk_size: int = 400,
        chunk_overlap: int = 50
    ) -> List:
        """
        Load and split a document into chunks
        
        Args:
            file_path: Path to the document file
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between consecutive chunks
            
        Returns:
            List of document chunks
        """
        # Determine file type and load accordingly
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.txt' or file_ext == '.md':
            loader = TextLoader(file_path)
        elif file_ext == '.pdf':
            from langchain_community.document_loaders import PyPDFLoader
            loader = PyPDFLoader(file_path)
        elif file_ext == '.docx':
            from langchain_community.document_loaders import Docx2txtLoader
            loader = Docx2txtLoader(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_ext}")
        
        # Load documents
        docs = loader.load()
        
        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = splitter.split_documents(docs)
        
        return chunks