"""
Configuration settings for the LLM Query-Retrieval System
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

class Settings(BaseSettings):
    """Application settings with environment variable support"""

    # API Configuration
    API_TOKEN: str = "065e57710dfed39cbec7d17db18a98f36b5f7a3966e9056c52d48b12f10b2a32"
    
    # OpenAI Configuration
    OPENAI_API_KEY: str
    OPENAI_MODEL: str = "gpt-4"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    MAX_TOKENS: int = 1000
    TEMPERATURE: float = 0.1

    # Pinecone Configuration (optional)
    PINECONE_API_KEY: Optional[str] = None
    PINECONE_ENVIRONMENT: Optional[str] = None
    PINECONE_INDEX_NAME: str = "document-queries"

    # Document Processing
    MAX_CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    MAX_DOCUMENT_SIZE: int = 50 * 1024 * 1024  # 50MB

    # Retrieval Configuration
    TOP_K_CHUNKS: int = 5
    SIMILARITY_THRESHOLD: float = 0.7

    # Performance Settings
    REQUEST_TIMEOUT: int = 300  # 5 minutes
    MAX_CONCURRENT_REQUESTS: int = 10

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True
    )

# Global settings instance
settings = Settings()
