"""
Utility functions for the LLM Query-Retrieval System
"""

import requests
import os
import tempfile
import logging
import re
import hashlib
from urllib.parse import urlparse, parse_qs
from typing import List, Optional
import asyncio
import aiohttp
from pathlib import Path

logger = logging.getLogger(__name__)

def setup_logging():
    """Setup logging configuration"""
    from config import settings
    
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL),
        format=settings.LOG_FORMAT,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('query_system.log')
        ]
    )

def validate_blob_url(url: str) -> bool:
    """
    Validate Azure Blob Storage URL format
    
    Args:
        url: Blob URL to validate
        
    Returns:
        True if valid blob URL
    """
    try:
        parsed = urlparse(url)
        
        # Check if it's a valid URL
        if not all([parsed.scheme, parsed.netloc]):
            return False
        
        # Check for Azure blob storage patterns
        blob_patterns = [
            'blob.core.windows.net',
            'blob.core.chinacloudapi.cn',
            'blob.core.cloudapi.de',
            'blob.core.usgovcloudapi.net'
        ]
        
        is_blob_url = any(pattern in parsed.netloc for pattern in blob_patterns)
        
        # Check for SAS token parameters
        query_params = parse_qs(parsed.query)
        has_sas = any(param in query_params for param in ['sv', 'sig', 'se'])
        
        return is_blob_url and has_sas
        
    except Exception as e:
        logger.error(f"URL validation error: {e}")
        return False

async def download_document(url: str) -> str:
    """
    Download document from blob URL asynchronously
    
    Args:
        url: Blob URL to download from
        
    Returns:
        Path to downloaded temporary file
    """
    logger.info(f"Downloading document from: {url[:50]}...")
    
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
            async with session.get(url) as response:
                response.raise_for_status()
                
                # Get content type and determine file extension
                content_type = response.headers.get('content-type', '')
                file_ext = _get_file_extension_from_url_or_content_type(url, content_type)
                
                # Create temporary file
                temp_file = tempfile.NamedTemporaryFile(
                    delete=False, 
                    suffix=file_ext,
                    prefix='doc_'
                )
                
                # Download in chunks to handle large files
                async for chunk in response.content.iter_chunked(8192):
                    temp_file.write(chunk)
                
                temp_file.close()
                
                file_size = os.path.getsize(temp_file.name)
                logger.info(f"Downloaded {file_size} bytes to {temp_file.name}")
                
                return temp_file.name
                
    except Exception as e:
        logger.error(f"Download error: {e}")
        raise Exception(f"Failed to download document: {str(e)}")

def _get_file_extension_from_url_or_content_type(url: str, content_type: str) -> str:
    """Determine file extension from URL or content type"""
    # Try URL first
    parsed_url = urlparse(url)
    path = parsed_url.path
    if '.' in path:
        ext = os.path.splitext(path)[1].lower()
        if ext in ['.pdf', '.docx', '.eml', '.msg', '.txt']:
            return ext
    
    # Try content type
    content_type_map = {
        'application/pdf': '.pdf',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document': '.docx',
        'application/msword': '.doc',
        'message/rfc822': '.eml',
        'application/vnd.ms-outlook': '.msg',
        'text/plain': '.txt'
    }
    
    return content_type_map.get(content_type.lower(), '.pdf')

def cleanup_temp_files(file_paths: Optional[List[str]] = None):
    """
    Clean up temporary files
    
    Args:
        file_paths: Specific files to clean up, or None for all temp files
    """
    if file_paths:
        for file_path in file_paths:
            try:
                if os.path.exists(file_path):
                    os.unlink(file_path)
                    logger.info(f"Cleaned up temp file: {file_path}")
            except Exception as e:
                logger.warning(f"Failed to cleanup {file_path}: {e}")
    else:
        # Clean up all temp files with our prefix
        temp_dir = tempfile.gettempdir()
        for file_path in Path(temp_dir).glob('doc_*'):
            try:
                file_path.unlink()
                logger.info(f"Cleaned up temp file: {file_path}")
            except Exception as e:
                logger.warning(f"Failed to cleanup {file_path}: {e}")

def extract_document_metadata(file_path: str) -> dict:
    """Extract metadata from document file"""
    try:
        stat = os.stat(file_path)
        return {
            'file_size': stat.st_size,
            'file_extension': os.path.splitext(file_path)[1].lower(),
            'created_time': stat.st_ctime,
            'modified_time': stat.st_mtime
        }
    except Exception as e:
        logger.warning(f"Failed to extract metadata: {e}")
        return {}

def sanitize_text(text: str) -> str:
    """Sanitize text for safe processing"""
    # Remove control characters
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x84\x86-\x9f]', '', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove excessive punctuation
    text = re.sub(r'[.]{3,}', '...', text)
    text = re.sub(r'[-]{3,}', '---', text)
    
    return text.strip()

def calculate_text_hash(text: str) -> str:
    """Calculate hash for text content"""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def chunk_text_by_sentences(text: str, max_chunk_size: int = 1000) -> List[str]:
    """Chunk text by sentences while respecting size limits"""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = []
    current_size = 0
    
    for sentence in sentences:
        sentence_size = len(sentence)
        
        if current_size + sentence_size > max_chunk_size and current_chunk:
            chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_size = sentence_size
        else:
            current_chunk.append(sentence)
            current_size += sentence_size
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks

def format_response_for_api(answers: List[str]) -> dict:
    """Format answers for API response"""
    return {
        "answers": answers,
        "metadata": {
            "total_questions": len(answers),
            "processing_timestamp": str(asyncio.get_event_loop().time()),
            "system_version": "1.0.0"
        }
    }

class PerformanceMonitor:
    """Simple performance monitoring utility"""
    
    def __init__(self):
        self.metrics = {}
    
    def start_timer(self, operation: str):
        """Start timing an operation"""
        import time
        self.metrics[operation] = {'start': time.time()}
    
    def end_timer(self, operation: str):
        """End timing an operation"""
        import time
        if operation in self.metrics:
            self.metrics[operation]['end'] = time.time()
            self.metrics[operation]['duration'] = (
                self.metrics[operation]['end'] - self.metrics[operation]['start']
            )
    
    def get_metrics(self) -> dict:
        """Get all performance metrics"""
        return self.metrics
    
    def log_metrics(self):
        """Log performance metrics"""
        for operation, data in self.metrics.items():
            if 'duration' in data:
                logger.info(f"Operation '{operation}' took {data['duration']:.2f} seconds")
