"""
Test Client for Document Q&A API
Demonstrates how to use the API endpoints
"""

import requests
import sys
from pathlib import Path
import time


class DocumentQAClient:
    """Client for interacting with Document Q&A API"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session_id = None
    
    def check_health(self):
        """Check if the API is running"""
        try:
            response = requests.get(f"{self.base_url}/")
            if response.status_code == 200:
                print("✅ API is running")
                return True
            else:
                print(f"❌ API returned status code: {response.status_code}")
                return False
        except requests.exceptions.ConnectionError:
            print("❌ Could not connect to API. Is the server running?")
            return False
    
    def upload_document(self, file_path: str, chunk_size: int = 400, chunk_overlap: int = 50):
        """Upload a document"""
        if not Path(file_path).exists():
            print(f"❌ File not found: {file_path}")
            return None
        
        print(f"\n📤 Uploading document: {file_path}")
        
        with open(file_path, "rb") as f:
            files = {"file": f}
            data = {
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap
            }
            
            response = requests.post(
                f"{self.base_url}/upload",
                files=files,
                data=data
            )
        
        if response.status_code == 200:
            result = response.json()
            self.session_id = result["session_id"]
            print(f"✅ Document uploaded successfully")
            print(f"   Session ID: {self.session_id}")
            print(f"   Document: {result['document_name']}")
            print(f"   Chunks: {result['chunk_count']}")
            return result
        else:
            print(f"❌ Upload failed: {response.text}")
            return None
    
    def ask_question(self, question: str, k: int = 5):
        """Ask a question"""
        if not self.session_id:
            print("❌ No active session. Upload a document first.")
            return None
        
        print(f"\n❓ Question: {question}")
        
        payload = {
            "session_id": self.session_id,
            "question": question,
            "k": k
        }
        
        response = requests.post(
            f"{self.base_url}/ask",
            json=payload
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"\n💡 Answer:")
            print(f"   {result['answer']}")
            print(f"\n📚 Sources used: {len(result['sources'])} chunks")
            
            if len(result['sources']) > 0:
                print(f"\n📄 First source preview:")
                preview = result['sources'][0]['content'][:150]
                print(f"   {preview}...")
            
            return result
        else:
            print(f"❌ Question failed: {response.text}")
            return None
    
    def get_session_info(self, session_id: str = None):
        """Get session information"""
        sid = session_id or self.session_id
        if not sid:
            print("❌ No session ID provided")
            return None
        
        response = requests.get(f"{self.base_url}/sessions/{sid}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"\n📊 Session Information:")
            print(f"   Session ID: {result['session_id']}")
            print(f"   Document: {result['document_name']}")
            print(f"   Created: {result['created_at']}")
            print(f"   Chunks: {result['chunk_count']}")
            return result
        else:
            print(f"❌ Failed to get session info: {response.text}")
            return None
    
    def list_sessions(self):
        """List all sessions"""
        response = requests.get(f"{self.base_url}/sessions")
        
        if response.status_code == 200:
            result = response.json()
            print(f"\n📋 Active Sessions: {result['count']}")
            for session in result['sessions']:
                print(f"   - {session['document_name']} ({session['session_id'][:8]}...)")
            return result
        else:
            print(f"❌ Failed to list sessions: {response.text}")
            return None
    
    def delete_session(self, session_id: str = None):
        """Delete a session"""
        sid = session_id or self.session_id
        if not sid:
            print("❌ No session ID provided")
            return False
        
        response = requests.delete(f"{self.base_url}/sessions/{sid}")
        
        if response.status_code == 200:
            print(f"✅ Session deleted: {sid}")
            if sid == self.session_id:
                self.session_id = None
            return True
        else:
            print(f"❌ Failed to delete session: {response.text}")
            return False


def demo():
    """Run a demo of the API"""
    print("=" * 60)
    print("Document Q&A API - Demo Client")
    print("=" * 60)
    
    # Initialize client
    client = DocumentQAClient()
    
    # Check if API is running
    if not client.check_health():
        print("\n⚠️  Make sure the server is running:")
        print("   python main.py")
        return
    
    # Get document path from user
    if len(sys.argv) > 1:
        doc_path = sys.argv[1]
    else:
        print("\n📁 Enter the path to your document:")
        doc_path = input("   > ").strip()
    
    if not doc_path:
        print("❌ No document path provided")
        return
    
    # Upload document
    result = client.upload_document(doc_path)
    if not result:
        return
    
    # Interactive Q&A
    print("\n" + "=" * 60)
    print("Ask questions about your document (type 'quit' to exit)")
    print("=" * 60)
    
    sample_questions = [
        "What is this document about?",
        "Can you summarize the main points?",
        "What are the key concepts discussed?"
    ]
    
    print("\n💭 Sample questions you could ask:")
    for i, q in enumerate(sample_questions, 1):
        print(f"   {i}. {q}")
    
    while True:
        print("\n" + "-" * 60)
        question = input("Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        if not question:
            continue
        
        # Ask question
        start_time = time.time()
        client.ask_question(question)
        elapsed = time.time() - start_time
        print(f"\n⏱️  Response time: {elapsed:.2f}s")
    
    # Show session info
    client.get_session_info()
    
    # Ask about cleanup
    print("\n🗑️  Do you want to delete this session? (y/n)")
    response = input("   > ").strip().lower()
    if response in ['y', 'yes']:
        client.delete_session()
    
    print("\n👋 Thanks for using Document Q&A API!")


if __name__ == "__main__":
    demo()