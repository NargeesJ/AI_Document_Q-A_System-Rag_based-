"""
Q&A Engine Module
Handles vector store creation and question answering
"""

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from typing import List, Dict
import os


class QAEngine:
    """Question Answering Engine using RAG"""
    
    def __init__(
        self,
        embedding_model: str = "all-minilm",
        llm_model: str = "gemma3",
        temperature: float = 0.5
    ):
        """
        Initialize QA Engine
        
        Args:
            embedding_model: Ollama embedding model name
            llm_model: Ollama LLM model name
            temperature: LLM temperature for generation
        """
        self.embedding_model = OllamaEmbeddings(model=embedding_model)
        self.llm = ChatOllama(model=llm_model, temperature=temperature)
        self.vectorstore = None
        self.retriever = None
        
        # Create prompt template
        self.rag_prompt = ChatPromptTemplate.from_messages([
            ("system", """Answer the user's question based ONLY on the following context.
If the information is not in the context, state that you cannot answer based on the provided document.
Be concise and accurate in your response.

Context:
{context}"""),
            ("user", "{question}"),
        ])
    
    def create_vectorstore(self, chunks: List, save_path: str = None):
        """
        Create FAISS vector store from document chunks
        
        Args:
            chunks: List of document chunks
            save_path: Optional path to save the vector store
        """
        self.vectorstore = FAISS.from_documents(chunks, self.embedding_model)
        
        if save_path:
            self.vectorstore.save_local(save_path)
    
    def load_vectorstore(self, load_path: str):
        """
        Load a saved FAISS vector store
        
        Args:
            load_path: Path to the saved vector store
        """
        self.vectorstore = FAISS.load_local(
            load_path,
            self.embedding_model,
            allow_dangerous_deserialization=True
        )
    
    def format_docs(self, docs: List) -> str:
        """
        Format documents for context
        
        Args:
            docs: List of retrieved documents
            
        Returns:
            Formatted string of document contents
        """
        return "\n\n".join(doc.page_content for doc in docs)
    
    def answer_question(self, question: str, k: int = 5) -> Dict:
        """
        Answer a question using RAG
        
        Args:
            question: Question to answer
            k: Number of relevant chunks to retrieve
            
        Returns:
            Dictionary with answer and source information
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore or load_vectorstore first.")
        
        # Set up retriever
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})
        
        # Build RAG chain
        rag_chain = RunnableParallel({
            "context": self.retriever,
            "answer": (
                RunnableParallel({
                    "context": self.retriever | self.format_docs,
                    "question": RunnablePassthrough(),
                })
                | self.rag_prompt
                | self.llm
                | StrOutputParser()
            )
        })
        
        # Get answer
        result = rag_chain.invoke(question)
        
        # Format source documents
        sources = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in result["context"]
        ]
        
        return {
            "answer": result["answer"],
            "sources": sources
        }
    
    def similarity_search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Perform similarity search without generating an answer
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of similar documents
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized.")
        
        docs = self.vectorstore.similarity_search(query, k=k)
        
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in docs
        ]