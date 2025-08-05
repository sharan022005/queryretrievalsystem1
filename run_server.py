"""
Production server runner with proper configuration
"""

import uvicorn
import os
import logging
from config import settings

def main():
    """Run the FastAPI server with production settings"""
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL),
        format=settings.LOG_FORMAT
    )
    
    # Server configuration
    config = {
        "app": "main:app",
        "host": "0.0.0.0",
        "port": 8000,
        "reload": False,  # Set to True for development
        "workers": 1,  # Increase for production
        "log_level": settings.LOG_LEVEL.lower(),
        "access_log": True,
        "timeout_keep_alive": 30,
        "timeout_graceful_shutdown": 30
    }
    
    print("Starting LLM Query-Retrieval System...")
    print(f"Server will be available at: http://localhost:8000")
    print(f"API Documentation: http://localhost:8000/docs")
    print(f"Health Check: http://localhost:8000/health")
    
    uvicorn.run(**config)

if __name__ == "__main__":
    main()
