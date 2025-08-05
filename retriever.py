import faiss
import numpy as np
from typing import List, Tuple
import os

class DocumentRetriever:
    def __init__(self):
        self.index = None
        self.chunks = []
        self.embeddings = []
    
    def build_faiss_index(self, embeddings: np.ndarray, chunks: List[str]):
        """Build FAISS index for similarity search"""
        try:
            self.chunks = chunks
            self.embeddings = embeddings
            
            # Create FAISS index
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings.astype('float32'))
            
        except Exception as e:
            raise Exception(f"Error building FAISS index: {str(e)}")
    
    def retrieve_relevant_chunks(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Retrieve most relevant chunks for a query"""
        try:
            from embedder import DocumentEmbedder
            embedder = DocumentEmbedder()
            
            # Get query embedding
            query_embedding = embedder.embed_query(query)
            query_embedding = np.array([query_embedding]).astype('float32')
            
            # Normalize query embedding
            faiss.normalize_L2(query_embedding)
            
            # Search for similar chunks
            scores, indices = self.index.search(query_embedding, top_k)
            
            # Return chunks with scores
            results = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx < len(self.chunks):
                    results.append((self.chunks[idx], float(score)))
            
            return results
            
        except Exception as e:
            raise Exception(f"Error retrieving chunks: {str(e)}")
    
    def setup_index(self, embeddings: np.ndarray, chunks: List[str]):
        """Setup the retrieval index"""
        self.build_faiss_index(embeddings, chunks)
