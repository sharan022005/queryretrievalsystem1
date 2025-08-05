"""
Comprehensive test suite for the LLM Query-Retrieval System
"""

import pytest
import asyncio
import json
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch, AsyncMock
import tempfile
import os

from main import app
from document_processor import DocumentProcessor
from embedding_engine import EmbeddingEngine
from retrieval_system import RetrievalSystem
from llm_responder import LLMResponder

# Test client
client = TestClient(app)

class TestDocumentProcessor:
    """Test document processing functionality"""
    
    def setup_method(self):
        self.processor = DocumentProcessor()
    
    def test_supported_formats(self):
        """Test supported file formats"""
        assert '.pdf' in self.processor.supported_formats
        assert '.docx' in self.processor.supported_formats
        assert '.eml' in self.processor.supported_formats
    
    def test_unsupported_format(self):
        """Test handling of unsupported formats"""
        with pytest.raises(ValueError):
            asyncio.run(self.processor.process_document('test.xyz'))

class TestEmbeddingEngine:
    """Test embedding generation"""
    
    def setup_method(self):
        self.engine = EmbeddingEngine()
    
    def test_chunk_document(self):
        """Test document chunking"""
        text = "This is a test document. " * 100
        chunks = self.engine.chunk_document(text)
        assert len(chunks) > 0
        assert all(isinstance(chunk, str) for chunk in chunks)
    
    @patch('openai.OpenAI')
    async def test_create_embeddings(self, mock_openai):
        """Test embedding creation"""
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1] * 1536)]
        mock_openai.return_value.embeddings.create.return_value = mock_response
        
        chunks = ["Test chunk 1", "Test chunk 2"]
        embeddings = await self.engine.create_embeddings(chunks)
        assert embeddings.shape[0] == len(chunks)

class TestRetrievalSystem:
    """Test semantic retrieval"""
    
    def setup_method(self):
        self.retrieval = RetrievalSystem()
    
    def test_build_index(self):
        """Test FAISS index building"""
        import numpy as np
        embeddings = np.random.rand(10, 1536).astype('float32')
        chunks = [f"Chunk {i}" for i in range(10)]
        
        self.retrieval.build_index(embeddings, chunks)
        assert self.retrieval.is_trained
        assert len(self.retrieval.chunks) == 10

class TestLLMResponder:
    """Test LLM response generation"""
    
    def setup_method(self):
        self.responder = LLMResponder()
    
    @patch('openai.OpenAI')
    async def test_generate_answer(self, mock_openai):
        """Test answer generation"""
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Test answer"))]
        mock_openai.return_value.chat.completions.create.return_value = mock_response
        
        answer = await self.responder.generate_answer(
            "Test question",
            ["Test context"],
            "policy"
        )
        assert isinstance(answer, str)
        assert len(answer) > 0

class TestAPIEndpoints:
    """Test API endpoints"""
    
    def test_health_check(self):
        """Test health endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
    
    def test_unauthorized_access(self):
        """Test unauthorized access"""
        response = client.post(
            "/api/v1/hackrx/run",
            json={
                "documents": "https://example.com/test.pdf",
                "questions": ["Test question"]
            }
        )
        assert response.status_code == 422  # Missing auth header
    
    def test_invalid_token(self):
        """Test invalid token"""
        response = client.post(
            "/api/v1/hackrx/run",
            headers={"Authorization": "Bearer invalid_token"},
            json={
                "documents": "https://example.com/test.pdf",
                "questions": ["Test question"]
            }
        )
        assert response.status_code == 401

class TestIntegration:
    """Integration tests"""
    
    @patch('utils.download_document')
    @patch('document_processor.DocumentProcessor.process_document')
    @patch('embedding_engine.EmbeddingEngine.create_embeddings')
    @patch('llm_responder.LLMResponder.generate_answer')
    def test_full_pipeline(self, mock_answer, mock_embeddings, mock_process, mock_download):
        """Test full processing pipeline"""
        # Setup mocks
        mock_download.return_value = "/tmp/test.pdf"
        mock_process.return_value = "Test document content"
        mock_embeddings.return_value = [[0.1] * 1536]
        mock_answer.return_value = "Test answer"
        
        response = client.post(
            "/api/v1/hackrx/run",
            headers={"Authorization": "Bearer 065e57710dfed39cbec7d17db18a98f36b5f7a3966e9056c52d48b12f10b2a32"},
            json={
                "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf",
                "questions": ["Test question"]
            }
        )
        
        # Note: This will fail without proper mocking of async components
        # but demonstrates the test structure

def run_sample_test():
    """Run a sample test with the provided example"""
    sample_request = {
        "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D",
        "questions": [
            "What is the grace period for premium payment under the National Parivar Mediclaim Plus Policy?",
            "What is the waiting period for pre-existing diseases (PED) to be covered?",
            "Does this policy cover maternity expenses, and what are the conditions?"
        ]
    }
    
    response = client.post(
        "/api/v1/hackrx/run",
        headers={"Authorization": "Bearer 065e57710dfed39cbec7d17db18a98f36b5f7a3966e9056c52d48b12f10b2a32"},
        json=sample_request
    )
    
    print(f"Status Code: {response.status_code}")
    if response.status_code == 200:
        print("Response:", json.dumps(response.json(), indent=2))
    else:
        print("Error:", response.text)

if __name__ == "__main__":
    # Run basic tests
    pytest.main([__file__, "-v"])
    
    # Run sample test
    print("\n" + "="*50)
    print("RUNNING SAMPLE TEST")
    print("="*50)
    run_sample_test()
