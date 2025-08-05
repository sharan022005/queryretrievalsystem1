from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
import numpy as np
from typing import List
import os

class DocumentEmbedder:
    def __init__(self):
        self.embeddings_model = OpenAIEmbeddings(
            openai_api_key=os.getenv('OPENAI_API_KEY')
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        self.chunks = []
        self.embeddings = []
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        try:
            chunks = self.text_splitter.split_text(text)
            self.chunks = chunks
            return chunks
        except Exception as e:
            raise Exception(f"Error chunking text: {str(e)}")
    
    def create_embeddings(self, chunks: List[str]) -> np.ndarray:
        """Generate embeddings for text chunks"""
        try:
            embeddings = self.embeddings_model.embed_documents(chunks)
            self.embeddings = np.array(embeddings)
            return self.embeddings
        except Exception as e:
            raise Exception(f"Error creating embeddings: {str(e)}")
    
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a single query"""
        try:
            query_embedding = self.embeddings_model.embed_query(query)
            return np.array(query_embedding)
        except Exception as e:
            raise Exception(f"Error embedding query: {str(e)}")
