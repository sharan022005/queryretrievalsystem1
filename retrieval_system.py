"""
Advanced retrieval system using scikit-learn for semantic search
Windows-compatible alternative to FAISS
"""

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Tuple, Dict, Any
import logging
from dataclasses import dataclass

from config import settings

logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    """Result from semantic retrieval"""
    chunk: str
    score: float
    index: int
    metadata: Dict[str, Any] = None

class RetrievalSystem:
    """Semantic retrieval system using scikit-learn"""
    
    def __init__(self):
        self.chunks = []
        self.embeddings = None
        self.is_trained = False
    
    def build_index(self, embeddings: np.ndarray, chunks: List[str]):
        """
        Build index for efficient similarity search
        
        Args:
            embeddings: Document chunk embeddings
            chunks: Corresponding text chunks
        """
        logger.info(f"Building search index for {len(chunks)} chunks")
        
        self.chunks = chunks
        self.embeddings = embeddings.astype('float32')
        
        # Normalize embeddings for cosine similarity
        from sklearn.preprocessing import normalize
        self.embeddings = normalize(self.embeddings, norm='l2')
        
        self.is_trained = True
        logger.info(f"Search index built successfully with {len(chunks)} chunks")
    
    def retrieve_context(self, query: str, top_k: int = None) -> List[RetrievalResult]:
        """
        Retrieve most relevant chunks for a query
        
        Args:
            query: Natural language query
            top_k: Number of chunks to retrieve
            
        Returns:
            List of retrieval results with scores
        """
        if not self.is_trained:
            raise ValueError("Index not built. Call build_index() first.")
        
        if top_k is None:
            top_k = settings.TOP_K_CHUNKS
        
        logger.info(f"Retrieving top {top_k} chunks for query: {query[:50]}...")
        
        # Import here to avoid circular imports
        from embedding_engine import EmbeddingEngine
        embedding_engine = EmbeddingEngine()
        
        # Get query embedding
        import asyncio
        loop = asyncio.get_event_loop()
        query_embedding = loop.run_until_complete(embedding_engine.embed_query(query))
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        
        # Normalize query embedding
        from sklearn.preprocessing import normalize
        query_embedding = normalize(query_embedding, norm='l2')
        
        # Calculate cosine similarities
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top-k results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Filter results by similarity threshold
        results = []
        for idx in top_indices:
            score = similarities[idx]
            if score >= settings.SIMILARITY_THRESHOLD:
                results.append(RetrievalResult(
                    chunk=self.chunks[idx],
                    score=float(score),
                    index=int(idx),
                    metadata={
                        'chunk_length': len(self.chunks[idx]),
                        'position': idx / len(self.chunks)
                    }
                ))
        
        logger.info(f"Retrieved {len(results)} relevant chunks")
        return results
    
    def get_contextual_chunks(self, query: str, top_k: int = None) -> List[str]:
        """
        Get contextual chunks with enhanced context preservation
        
        Args:
            query: Natural language query
            top_k: Number of chunks to retrieve
            
        Returns:
            List of contextually enhanced chunks
        """
        results = self.retrieve_context(query, top_k)
        
        if not results:
            return []
        
        # Enhance chunks with surrounding context
        enhanced_chunks = []
        for result in results:
            enhanced_chunk = self._enhance_chunk_context(result)
            enhanced_chunks.append(enhanced_chunk)
        
        return enhanced_chunks
    
    def _enhance_chunk_context(self, result: RetrievalResult) -> str:
        """Enhance chunk with surrounding context"""
        chunk_idx = result.index
        chunk = result.chunk
        
        # Add surrounding chunks for better context
        context_parts = []
        
        # Add previous chunk if available
        if chunk_idx > 0:
            prev_chunk = self.chunks[chunk_idx - 1]
            context_parts.append(f"[Previous context]: {prev_chunk[-200:]}")
        
        # Add main chunk
        context_parts.append(f"[Main content]: {chunk}")
        
        # Add next chunk if available
        if chunk_idx < len(self.chunks) - 1:
            next_chunk = self.chunks[chunk_idx + 1]
            context_parts.append(f"[Following context]: {next_chunk[:200]}")
        
        # Add metadata
        context_parts.append(f"[Relevance score]: {result.score:.3f}")
        
        return "\n\n".join(context_parts)
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the current index"""
        if not self.is_trained:
            return {"status": "not_trained"}
        
        return {
            "status": "trained",
            "total_chunks": len(self.chunks),
            "dimension": self.embeddings.shape[1] if self.embeddings is not None else 0,
            "index_type": "sklearn_cosine_similarity",
            "total_vectors": len(self.chunks)
        }
