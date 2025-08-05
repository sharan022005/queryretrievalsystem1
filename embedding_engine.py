"""
Embedding engine for document chunking and vector generation
Supports both OpenAI embeddings and local alternatives
"""

from typing import List, Tuple, Optional
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import pickle
import os
import numpy as np

# Try to import sentence transformers for local embeddings
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

from openai import OpenAI
from config import settings

logger = logging.getLogger(__name__)

class EmbeddingEngine:
    """Advanced embedding engine with caching and optimization"""
    
    def __init__(self):
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.EMBEDDING_MODEL
        self.cache_dir = "embeddings_cache"
        self.executor = ThreadPoolExecutor(max_workers=4)
        
        # Initialize local model as fallback
        self.local_model = None
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.local_model = SentenceTransformer('all-MiniLM-L6-v2')
                logger.info("Local embedding model loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load local model: {e}")
        
        # Initialize text splitter
        self.text_splitter = self._create_text_splitter()
        
        # Create cache directory
        os.makedirs(self.cache_dir, exist_ok=True)
    
    def _create_text_splitter(self):
        """Create text splitter without langchain dependency"""
        class SimpleTextSplitter:
            def __init__(self, chunk_size=1000, chunk_overlap=200):
                self.chunk_size = chunk_size
                self.chunk_overlap = chunk_overlap
            
            def split_text(self, text: str) -> List[str]:
                chunks = []
                start = 0
                
                while start < len(text):
                    end = start + self.chunk_size
                    chunk = text[start:end]
                    
                    # Try to break at sentence boundaries
                    if end < len(text):
                        last_period = chunk.rfind('.')
                        last_newline = chunk.rfind('\n')
                        break_point = max(last_period, last_newline)
                        
                        if break_point > start + self.chunk_size // 2:
                            chunk = text[start:start + break_point + 1]
                            end = start + break_point + 1
                    
                    chunks.append(chunk.strip())
                    start = end - self.chunk_overlap
                
                return [chunk for chunk in chunks if chunk]
        
        return SimpleTextSplitter(
            chunk_size=settings.MAX_CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )
    
    def chunk_document(self, text: str) -> List[str]:
        """
        Split document into semantically meaningful chunks
        
        Args:
            text: Document text to chunk
            
        Returns:
            List of text chunks with preserved context
        """
        logger.info(f"Chunking document of {len(text)} characters")
        
        # Split text into chunks
        chunks = self.text_splitter.split_text(text)
        
        # Post-process chunks for better semantic coherence
        processed_chunks = self._post_process_chunks(chunks)
        
        logger.info(f"Created {len(processed_chunks)} chunks")
        return processed_chunks
    
    def _post_process_chunks(self, chunks: List[str]) -> List[str]:
        """Post-process chunks to improve semantic coherence"""
        processed = []
        
        for i, chunk in enumerate(chunks):
            # Clean chunk
            chunk = chunk.strip()
            if not chunk:
                continue
            
            # Add context markers for better retrieval
            if i > 0:
                # Add reference to previous chunk for context
                prev_end = chunks[i-1][-100:] if len(chunks[i-1]) > 100 else chunks[i-1]
                chunk = f"[Previous context: ...{prev_end}]\n\n{chunk}"
            
            processed.append(chunk)
        
        return processed
    
    async def create_embeddings(self, chunks: List[str]) -> np.ndarray:
        """
        Create embeddings for text chunks with caching and batch processing
        
        Args:
            chunks: List of text chunks
            
        Returns:
            NumPy array of embeddings
        """
        logger.info(f"Creating embeddings for {len(chunks)} chunks")
        
        # Check cache first
        cache_key = self._get_cache_key(chunks)
        cached_embeddings = self._load_from_cache(cache_key)
        if cached_embeddings is not None:
            logger.info("Loaded embeddings from cache")
            return cached_embeddings
        
        try:
            # Try OpenAI first
            embeddings_array = await self._create_openai_embeddings(chunks)
        except Exception as e:
            logger.warning(f"OpenAI embeddings failed: {e}")
            if self.local_model:
                logger.info("Falling back to local embeddings")
                embeddings_array = await self._create_local_embeddings(chunks)
            else:
                raise Exception("Both OpenAI and local embeddings failed")
        
        # Cache the results
        self._save_to_cache(cache_key, embeddings_array)
        
        logger.info(f"Created embeddings with shape: {embeddings_array.shape}")
        return embeddings_array
    
    async def _create_openai_embeddings(self, chunks: List[str]) -> np.ndarray:
        """Create embeddings using OpenAI"""
        batch_size = 100
        all_embeddings = []
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            logger.info(f"Processing OpenAI batch {i//batch_size + 1}/{(len(chunks) + batch_size - 1)//batch_size}")
            
            batch_embeddings = await self._create_batch_embeddings(batch)
            all_embeddings.extend(batch_embeddings)
        
        return np.array(all_embeddings)
    
    async def _create_local_embeddings(self, chunks: List[str]) -> np.ndarray:
        """Create embeddings using local model"""
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            self.executor,
            lambda: self.local_model.encode(chunks)
        )
        return np.array(embeddings)
    
    async def _create_batch_embeddings(self, chunks: List[str]) -> List[List[float]]:
        """Create embeddings for a batch of chunks"""
        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                self.executor,
                lambda: self.client.embeddings.create(
                    input=chunks,
                    model=self.model
                )
            )
            
            return [embedding.embedding for embedding in response.data]
            
        except Exception as e:
            logger.error(f"Error creating embeddings: {e}")
            raise Exception(f"Embedding creation failed: {str(e)}")
    
    async def embed_query(self, query: str) -> np.ndarray:
        """Create embedding for a single query"""
        try:
            # Try OpenAI first
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                self.executor,
                lambda: self.client.embeddings.create(
                    input=[query],
                    model=self.model
                )
            )
            
            return np.array(response.data[0].embedding)
            
        except Exception as e:
            logger.warning(f"OpenAI query embedding failed: {e}")
            if self.local_model:
                loop = asyncio.get_event_loop()
                embedding = await loop.run_in_executor(
                    self.executor,
                    lambda: self.local_model.encode([query])
                )
                return np.array(embedding[0])
            else:
                raise Exception(f"Query embedding failed: {str(e)}")
    
    def _get_cache_key(self, chunks: List[str]) -> str:
        """Generate cache key for chunks"""
        content = "".join(chunks)
        return hashlib.md5(content.encode()).hexdigest()
    
    def _load_from_cache(self, cache_key: str) -> Optional[np.ndarray]:
        """Load embeddings from cache"""
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")
        return None
    
    def _save_to_cache(self, cache_key: str, embeddings: np.ndarray):
        """Save embeddings to cache"""
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(embeddings, f)
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")
